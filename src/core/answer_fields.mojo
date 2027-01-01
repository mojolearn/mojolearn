# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE'S ANSWERS AS RESULT FIELDS (lane core-forms, 2026-12-10; ~/mojolearn-evidence/briefs-20261210/
behind-c-CORE-ENTRIES.md B1, B3, B4). Every adapter assembled these answers itself from several C reads and the
manifest: get_params() one get_param per key and a per-kind decode (Julia `get_params`, R `.ml_param_values`, MATLAB
`get_params`, Lean `getParams`, Go / Rust / C++ the same loop); an attribute's presented value (Julia
`_attribute_value` / `_read_present` / `_read_item`, R, MATLAB, Lean, the Mojo API); a grid candidate's values (Julia
`_grid_candidate`). Here the core writes each answer ONCE as fields of the one RESULT grammar every adapter's ONE
nested reader already reads (core/result_store.mojo THE NESTING OF A DOTTED RESULT): a field's name is its path, a
LIST / TUPLE is listed in "@nesting", a rank-0 field a scalar, an ESTIMATOR field (dtype 13) a handle as given.

  answer_value_fields(value, at, as_tuple, fields, nesting)    a named value (get_params()[key], a grid candidate's
                                                               value) as the fields at path `at`
  answer_attribute_fields(plan, record, state, e, which, base, at, fields, nesting)
                                                               a fitted attribute's PRESENTED value (its
                                                               core/member_present.mojo form) at path `at`
  answer_join(at, part)                                        a child's path

Cost: once per public read (one get_params, one attribute answer), over the value's few parts; the one copy of an
array part is the copy the adapter's own read made (one, never two). Nothing per row or per step. Serial by nature:
one small value in order.
"""
from core.result_store import ResultArray, ResultNesting, RESULT_DTYPE_TEXT
from core.abi.abi_core import MemberPlan
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_BOOL, MEMBER_NONE,
    MEMBER_DATETIME_NS, member_dtype_bytes,
)
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_VALUE_DATETIMES, SCHEMA_VALUE_CALLABLE, SCHEMA_VALUE_OBJECT,
    SCHEMA_VALUE_BYTES, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH,
)
from core.member_param_tree import (
    SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE, TREE_DICT, TREE_ARRAY, TREE_RECORD, tree_kind, tree_count, tree_word,
)
from core.member_lent import lent_len, lent_f64_ptr
from core.member_schema_text import schema_float_repr
from core.member_schema_run import (
    SchemaAttributeRead, schema_attribute_read, schema_attribute_item, schema_attribute_items, schema_attribute_copy,
)
from core.member_present import (
    member_present_attribute, PRESENT_ARRAY, PRESENT_SCALAR, PRESENT_TEXTS, PRESENT_BOOL, PRESENT_LIST, PRESENT_NONE,
    PRESENT_OPTIONAL,
)
from core.member_present import MEMBER_FIELD_BYTES  # lane w14-core item 3: a U8 field that is one byte string
from core.index_base import index_base_add
from core.member_untyped import UNTYPED_MARK  # audit core-forms: an untyped whole double key read as Python's int
# lane core-asks (item 3): THE KEY SEGMENTS' writers, moved unchanged (core/result_keys.mojo)
from core.result_keys import answer_text_key, answer_int_key, answer_float_key

#: an ESTIMATOR field: one int64 handle a reader maps to its own model (capi MOJOLEARN_DTYPE_ESTIMATOR; the same word
#: core/member_result.mojo `_DTYPE_ESTIMATOR` restates)
comptime ANSWER_DTYPE_ESTIMATOR = 13


def answer_join(at: String, part: String) -> String:
    """The path of `part` inside the container at `at` ("" the root: the part alone)."""
    if at.byte_length() == 0:
        return part.copy()
    return at + "." + part


def _text_bytes(text: String) -> List[UInt8]:
    """`text`'s UTF-8 bytes and a NUL (one TEXT value)."""
    var src = text.as_bytes()
    var bytes = List[UInt8](capacity=len(src) + 1)
    for b in range(len(src)):  # small-loop(the bytes of one short text)
        bytes.append(src[b])
    bytes.append(UInt8(0))
    return bytes^


def answer_text(var name: String, text: String) -> ResultArray:
    """A rank-0 TEXT field of one value."""
    return ResultArray(name^, RESULT_DTYPE_TEXT, 0, 1, 0, _text_bytes(text))


def answer_texts(var name: String, items: List[String]) -> ResultArray:
    """A rank-1 TEXT field of len(items) NUL-ended values."""
    var bytes = List[UInt8]()
    for k in range(len(items)):  # small-loop(the value's texts, once per read)
        var src = items[k].as_bytes()
        for b in range(len(src)):  # small-loop(one text's bytes)
            bytes.append(src[b])
        bytes.append(UInt8(0))
    return ResultArray(name^, RESULT_DTYPE_TEXT, 1, len(items), 0, bytes^)


def answer_none(var name: String) -> ResultArray:
    """Python's None (MOJOLEARN_DTYPE_NONE: no element)."""
    return ResultArray(name^, MEMBER_NONE, 0, 0, 0, List[UInt8]())


def answer_i64(var name: String, value: Int64, dtype: Int = MEMBER_I64) -> ResultArray:
    """A rank-0 int64 field (`dtype` ANSWER_DTYPE_ESTIMATOR for a handle)."""
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = value
    return ResultArray(name^, dtype, 0, 1, 0, bytes^)


def answer_f64(var name: String, value: Float64) -> ResultArray:
    """A rank-0 float64 field."""
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = value
    return ResultArray(name^, MEMBER_F64, 0, 1, 0, bytes^)


def answer_bool(var name: String, value: Bool) -> ResultArray:
    """A rank-0 BOOL field (one byte, 0 false)."""
    var bytes = List[UInt8](length=1, fill=UInt8(1) if value else UInt8(0))
    return ResultArray(name^, MEMBER_BOOL, 0, 1, 0, bytes^)


def _shaped(var field: ResultArray, rank: Int, e0: Int, e1: Int, e2: Int) -> ResultArray:
    """`field`'s rank and extents in the store's terms (rank 0: 1 x 0; 1: e0 x 0; 2: e0 x e1; 3: e0 x e1 * e2 with
    every extent in `shape`)."""
    field.rank = rank
    if rank == 0:
        field.rows = 1
        field.cols = 0
    elif rank == 1:
        field.rows = e0
        field.cols = 0
    elif rank == 2:
        field.rows = e0
        field.cols = e1
    else:
        field.rows = e0
        field.cols = e1 * e2
        field.shape = [e0, e1, e2]
    return field^


# (Moved, lane core-asks item 3: `_all_digits`, `answer_text_key`, `answer_int_key`, `answer_float_key` are
# core/result_keys.mojo's, unchanged, imported above, so core/member_container_result.mojo writes label keys with them)


def _dict_number_key(x: Float64) -> String:
    """A DICT value's numeric key as a path segment: keys travel as float64 and a whole one is Python's int (as
    mojolearn_estimator_get_param_tree answers it: an INT node), any other a float."""
    if x == x and x > -9.0e18 and x < 9.0e18 and Float64(Int64(x)) == x:
        return answer_int_key(Int64(x))
    return answer_float_key(x)


def _key_text(value: SchemaValue, j: Int) raises -> String:
    """A TREE DICT node's key as a path segment (core/result_store.mojo THE KEY SEGMENTS): a TEXT `answer_text_key`, an
    INT `answer_int_key`, an untyped whole FLOAT (R's / MATLAB's double, member_param_tree `_row_node`) as an INT, any
    other FLOAT `answer_float_key`, True "%T", False "%F", None "%N" (each kind a reader can tell back, as the TREE
    read mojolearn_estimator_get_param_tree answers it)."""
    var kind = tree_kind(value, j)
    if kind == SCHEMA_VALUE_TEXT:
        return answer_text_key(value.texts[j])
    if kind == SCHEMA_VALUE_INT:
        return answer_int_key(tree_word(value, j))
    if kind == SCHEMA_VALUE_BOOL:
        return String("%T") if value.numbers[j] != 0.0 else String("%F")
    if kind == SCHEMA_VALUE_NONE:
        return String("%N")
    if kind == SCHEMA_VALUE_FLOAT:
        var x = value.numbers[j]
        if tree_word(value, j) == UNTYPED_MARK and x == x and x > -9.0e15 and x < 9.0e15 and Float64(Int64(x)) == x:
            return answer_int_key(Int64(x))
        return answer_float_key(x)
    raise Error("TypeError: mojolearn core: a dict key of node kind " + String(kind) + " is no key the RESULT carries")


def answer_number_key(x: Float64) -> String:
    """A numeric key as text (`_number_key`): its decimal digits when whole, else Python's repr. Public for the keyed
    states of mojolearn_estimator_present."""
    return _number_key(x)


def _raw_bytes(attr: SchemaAttributeRead) raises -> List[UInt8]:
    """A read's bytes as stored (one copy)."""
    var raw = List[UInt8](length=attr.bytes(), fill=UInt8(0))
    if len(raw) > 0:
        schema_attribute_copy(attr, Int(raw.unsafe_ptr()), len(raw), -1)
    return raw^


def answer_read_texts(attr: SchemaAttributeRead, var name: String) raises -> ResultArray:
    """A TEXT read (NUL-ended UTF-8 values) as a TEXT rank-1 field of its values, as stored (a tail without its NUL is
    one more value, NUL-ended here)."""
    var raw = _raw_bytes(attr)
    var values = 0
    for b in range(len(raw)):  # small-loop(the text read's bytes, once per read)
        if raw[b] == 0:
            values += 1
    if len(raw) > 0 and raw[len(raw) - 1] != 0:
        raw.append(UInt8(0))
        values += 1
    return ResultArray(name^, RESULT_DTYPE_TEXT, 1, values, 0, raw^)


def answer_read_text_form(attr: SchemaAttributeRead, var name: String, form: Int) raises -> ResultArray:
    """A U8 read in its stated text form (core/member_schema_types.mojo SCHEMA_TEXT_FORM_*; was Julia `_text_value`, R
    `.ml_text_value`, MATLAB `text_value`): utf8 / json ONE TEXT rank 0 (the bytes up to the last non-NUL: trailing NULs
    cut; a JSON text is never parsed), bool a BOOL rank 1 (byte != 0), uint8 the bytes as U8 rank 1. Python's None
    stays None."""
    if attr.none:
        return answer_none(name^)
    var raw = _raw_bytes(attr)
    if form == 1 or form == 2:
        var end = len(raw)
        while end > 0 and raw[end - 1] == 0:  # small-loop(the trailing NULs of one text)
            end -= 1
        raw.resize(end, UInt8(0))
        raw.append(UInt8(0))
        return ResultArray(name^, RESULT_DTYPE_TEXT, 0, 1, 0, raw^)
    if form == 3:
        for b in range(len(raw)):  # small-loop(the read's bytes, once per read)
            raw[b] = UInt8(1) if raw[b] != 0 else UInt8(0)
        var n = len(raw)
        return ResultArray(name^, MEMBER_BOOL, 1, n, 0, raw^)
    var count = len(raw)
    return ResultArray(name^, MEMBER_U8, 1, count, 0, raw^)


def answer_ragged_fields(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, which: Int,
                         at: String, mut fields: List[ResultArray], mut nesting: ResultNesting) raises:
    """A list of byte strings (SchemaAttribute.ragged_block; was Julia `_raggeds`' item reads) as a LIST at `at` of
    U8 rank-1 fields, each item's bytes as stored (a NUL among them kept). Once per read, one copy per item."""
    var n = schema_attribute_items(plan, record, state, e, which)
    if n < 0:
        n = 0
    nesting.as_list(at, n)
    for i in range(n):  # small-loop(the list's byte strings, once per read)
        fields.append(answer_byte_string(answer_join(at, String(i)),
                                         _raw_bytes(schema_attribute_item(plan, record, state, e, which, i))))


def answer_byte_string(var name: String, var raw: List[UInt8]) -> ResultArray:
    """ONE BYTE STRING as a U8 rank-1 field of its raw bytes (a NUL kept; its length the field's), word 14
    MOJOLEARN_FIELD_BYTES (lane w14-core item 3): the one form of a ragged attribute's items and of a BYTES value's items
    (`answer_value_fields`), so a language reads its byte string type from the pointer and the length. Once per item."""
    var count = len(raw)
    var field = ResultArray(name^, MEMBER_U8, 1, count, 0, raw^)
    field.unit = MEMBER_FIELD_BYTES
    return field^


def answer_key_texts(attr: SchemaAttributeRead) raises -> List[String]:
    """A keys read (keyed states' keys_from) as texts: a TEXT read its values, a numeric read each element's digits
    when whole (integers from their own words), else Python's repr (`answer_number_key`). One copy of the read."""
    var out = List[String]()
    if attr.none:
        return out^
    if attr.text:
        var raw = _raw_bytes(attr)
        var start = 0
        for b in range(len(raw)):  # small-loop(the keys' bytes, once per read)
            if raw[b] == 0:
                var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(
                    raw.unsafe_ptr()) + start), length=b - start)
                out.append(String(from_utf8=span))
                start = b + 1
        _ = len(raw)  # read through its address above
        return out^
    if _integer_words(attr.dtype):
        var integers = List[Int64](length=attr.rows * max(attr.cols, 1), fill=0)
        schema_attribute_copy(attr, Int(integers.unsafe_ptr()), 8 * len(integers), MEMBER_I64)
        for k in range(len(integers)):  # small-loop(the keys, once per read)
            out.append(String(integers[k]))
        return out^
    var values = _key_doubles(attr)
    for k in range(len(values)):  # small-loop(the keys, once per read)
        out.append(_number_key(values[k]))
    return out^


def _integer_words(dtype: Int) -> Bool:
    """Whether a keys read is stored as integers an int64 holds exactly (never read through float64)."""
    return dtype == MEMBER_I64 or dtype == MEMBER_I32 or dtype == MEMBER_U32 or dtype == MEMBER_I8 or dtype == MEMBER_U8


def _key_doubles(attr: SchemaAttributeRead) raises -> List[Float64]:
    """The keys of a read stored as floats."""
    var values = List[Float64](length=attr.rows * max(attr.cols, 1), fill=0.0)
    schema_attribute_copy(attr, Int(values.unsafe_ptr()), 8 * len(values), MEMBER_F64)
    return values^


def answer_key_numbers(attr: SchemaAttributeRead, mut fields: List[ResultArray]) raises:
    """THE NUMERIC KEYS OF KEYED STATES (lane w712): the form field "@keys" beside "@names", the keys as numbers, one per
    state: int64 when every key is whole, else float64; none for text keys. The names alone do not say whether "7" is the
    number 7 or a text, and Julia, MATLAB, Go and C++ each parsed them to guess. The read's one converter
    (core/member_convert.mojo) writes them in that dtype: keys stored as integers at any size; keys stored as floats as
    int64 only when every one is whole and inside +-9e18, where the conversion is exact (lane w712a: was the float64
    buffer rewritten in place as int64, and an integer key above 2^53 read through float64)."""
    if attr.none or attr.text:
        return
    var n = attr.rows * max(attr.cols, 1)
    var whole = True
    if not _integer_words(attr.dtype):
        var numbers = _key_doubles(attr)
        for k in range(n):  # small-loop(the keys, once per read)
            whole = whole and _is_whole(numbers[k])
    var words = List[UInt8](length=8 * n, fill=UInt8(0))
    schema_attribute_copy(attr, Int(words.unsafe_ptr()), 8 * n, MEMBER_I64 if whole else MEMBER_F64)
    fields.append(ResultArray(String("@keys"), MEMBER_I64 if whole else MEMBER_F64, 1, n, 0, words^))


def _is_whole(x: Float64) -> Bool:
    """A number an int64 holds exactly."""
    return x == x and x > -9.0e18 and x < 9.0e18 and Float64(Int64(x)) == x


def _number_key(x: Float64) -> String:
    """A numeric key: its decimal digits when whole, else Python's repr."""
    if _is_whole(x):
        return String(Int64(x))
    return schema_float_repr(x)


def _tree_leaf(value: SchemaValue, j: Int, var at: String) raises -> ResultArray:
    """TREE node j (a leaf) as one field at `at`."""
    var kind = tree_kind(value, j)
    if kind == SCHEMA_VALUE_NONE:
        return answer_none(at^)
    if kind == SCHEMA_VALUE_INT:
        return answer_i64(at^, tree_word(value, j))
    if kind == SCHEMA_VALUE_FLOAT:
        return answer_f64(at^, value.numbers[j])
    if kind == SCHEMA_VALUE_BOOL:
        return answer_bool(at^, value.numbers[j] != 0.0)
    if kind == SCHEMA_VALUE_ESTIMATOR:
        return answer_i64(at^, tree_word(value, j), ANSWER_DTYPE_ESTIMATOR)
    if kind == TREE_ARRAY:
        return answer_i64(at^, tree_word(value, j))  # (its position in the call's array block, as get_param_tree)
    # a TEXT and the digest-only leaves (bytes, a big int, any other value: their text) as text
    return answer_text(at^, value.texts[j])


def _tree_fields(value: SchemaValue, at: String, mut fields: List[ResultArray], mut nesting: ResultNesting) raises:
    """A TREE value (core/member_param_tree.mojo: n nodes pre-order) as fields under `at`: a LIST / TUPLE listed in
    "@nesting" with its items "<path>.<i>", a DICT / RECORD a mapping of its entries "<path>.<key>", each leaf one
    field. An explicit stack of the open containers (no recursion: AGENTS.md part 6); once per read, over its nodes."""
    var n = len(value.numbers)
    if n == 0:
        fields.append(answer_none(at.copy()))
        return
    var paths = List[String]()   # the open containers' paths
    var dicts = List[Bool]()     # whether each is a mapping (its children are key, value pairs)
    var left = List[Int]()       # the children (entries) each still owes
    var nexts = List[Int]()      # a sequence's next item index
    var j = 0
    var here = at.copy()
    while j < n:  # small-loop(the nodes of one nested value, once per read)
        var kind = tree_kind(value, j)
        var count = tree_count(value, j)
        if kind == TREE_LIST or kind == TREE_TUPLE:
            if kind == TREE_TUPLE:
                nesting.as_tuple(here, count)
            else:
                nesting.as_list(here, count)
            paths.append(here.copy())
            dicts.append(False)
            left.append(count)
            nexts.append(0)
        elif kind == TREE_DICT or kind == TREE_RECORD:
            if count == 0:
                nesting.as_empty_mapping(here)  # audit core-forms: an empty dict has no field to show it
            paths.append(here.copy())
            dicts.append(True)
            left.append(count)
            nexts.append(0)
        else:
            fields.append(_tree_leaf(value, j, here.copy()))
        j += 1
        # the next node's path: the innermost container that still owes a child
        while len(left) > 0 and left[len(left) - 1] == 0:  # small-loop(the containers this node closed)
            _ = paths.pop()
            _ = dicts.pop()
            _ = left.pop()
            _ = nexts.pop()
        if len(left) == 0:
            break
        var top = len(left) - 1
        left[top] -= 1
        if dicts[top]:
            if j >= n:
                raise Error("ValueError: mojolearn core: a TREE value's dict entry has no key node")
            here = answer_join(paths[top], _key_text(value, j))
            j += 1
        else:
            here = answer_join(paths[top], String(nexts[top]))
            nexts[top] += 1


def answer_value_fields(value: SchemaValue, at: String, as_tuple: Bool, mut fields: List[ResultArray],
                        mut nesting: ResultNesting) raises:
    """A NAMED VALUE (as the reader keeps it: get_params()[key], a grid candidate) as the fields at path `at` (B4's
    form): INT an int64 rank 0, FLOAT float64 rank 0, BOOL a BOOL rank 0, TEXT a TEXT rank 0 (a TEXTS value a TEXT rank
    1), None MOJOLEARN_DTYPE_NONE, NUMBERS a float64 rank 1 (an INTEGERS one int64) listed in "@nesting" as a TUPLE when
    `as_tuple` (the parameter's stated type is a tuple) else a LIST, ARRAY float64 (INTEGERS int64) rank 1 / 2,
    DATETIMES a DATETIME_NS rank 1 / 2, a DICT a mapping of its entries, a TREE its nested fields, an ESTIMATOR an
    ESTIMATOR field (the handle GIVEN), an ESTIMATOR_LIST a LIST of them ((name, handle) TUPLEs when named; 'drop' /
    'passthrough' as their TEXT). Once per value."""
    var kind = value.kind
    if kind == SCHEMA_VALUE_TREE:
        _tree_fields(value, at, fields, nesting)
        return
    if kind == SCHEMA_VALUE_NONE:
        fields.append(answer_none(at.copy()))
        return
    if kind == SCHEMA_VALUE_INT:
        fields.append(answer_i64(at.copy(), value.integer))
        return
    if kind == SCHEMA_VALUE_FLOAT:
        fields.append(answer_f64(at.copy(), value.number))
        return
    if kind == SCHEMA_VALUE_BOOL:
        fields.append(answer_bool(at.copy(), value.integer != 0))
        return
    if kind == SCHEMA_VALUE_TEXT:
        if len(value.texts) > 0:
            fields.append(answer_texts(at.copy(), value.texts))
        else:
            fields.append(answer_text(at.copy(), value.text))
        return
    if kind == SCHEMA_VALUE_BYTES:
        # lane w14-core item 3: a LIST at `at` of byte strings, each its raw bytes (`answer_byte_string`, the ragged
        # attribute's form): was one NUL-ended TEXT field, which cut an item at its first 0 byte and handed bytes that are
        # no UTF-8 to a text reader (TrainedBpeVocabulary's tokens: the single bytes 0 .. 255)
        var count = len(value.texts)
        nesting.as_list(at, count)
        for i in range(count):  # small-loop(the value's byte strings, once per read)
            var src = value.texts[i].as_bytes()
            var raw = List[UInt8](capacity=max(len(src), 1))
            for b in range(len(src)):  # small-loop(one byte string's bytes)
                raw.append(src[b])
            fields.append(answer_byte_string(answer_join(at, String(i)), raw^))
        return
    if kind == SCHEMA_VALUE_CALLABLE or kind == SCHEMA_VALUE_OBJECT:
        fields.append(answer_text(at.copy(), value.text))  # (its repr / its type's description, as given)
        return
    if kind == SCHEMA_VALUE_ESTIMATOR:
        var h = value.handles[0] if len(value.handles) > 0 else value.integer
        fields.append(answer_i64(at.copy(), h, ANSWER_DTYPE_ESTIMATOR))
        return
    if kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        var count = len(value.handles)
        var named = len(value.keys) == count and count > 0
        nesting.as_list(at, count)
        for i in range(count):  # small-loop(the list's estimators, once per read)
            var item = answer_join(at, String(i))
            var h = value.handles[i]
            var leaf = item.copy()
            if named:
                nesting.as_tuple(item, 2)
                fields.append(answer_text(answer_join(item, String("0")), value.keys[i]))
                leaf = answer_join(item, String("1"))
            if h == Int64(SCHEMA_HANDLE_DROP):
                fields.append(answer_text(leaf^, String("drop")))
            elif h == Int64(SCHEMA_HANDLE_PASSTHROUGH):
                fields.append(answer_text(leaf^, String("passthrough")))
            else:
                fields.append(answer_i64(leaf^, h, ANSWER_DTYPE_ESTIMATOR))
        return
    if kind == SCHEMA_VALUE_DICT:
        var text_keys = len(value.keys) > 0
        var n = len(value.keys) if text_keys else len(value.numbers) // 2
        var off = 0 if text_keys else n  # where the values start in `numbers`
        var texted = len(value.texts) == n
        var src = lent_f64_ptr(value)
        if n == 0:
            nesting.as_empty_mapping(at)  # audit core-forms: an empty dict has no field to show it
        for k in range(n):  # small-loop(the dict's entries, once per read)
            # audit core-forms: each key as its encoded segment (a "." in a text key or a float key's repr split the
            # path; a negative key read back as a text)
            var key = answer_text_key(value.keys[k]) if text_keys else _dict_number_key(src[unsafe_offset=k])
            var path = answer_join(at, key)
            if texted and value.texts[k].byte_length() > 0:
                fields.append(answer_text(path^, value.texts[k]))
            else:
                fields.append(answer_f64(path^, src[unsafe_offset=off + k]))
        _ = len(value.numbers)  # read through `src` above
        return
    if kind == SCHEMA_VALUE_NUMBERS or kind == SCHEMA_VALUE_ARRAY or kind == SCHEMA_VALUE_DATETIMES:
        var exact = len(value.exact) > 0
        var n = len(value.exact) if exact else lent_len(value)
        var dtype = MEMBER_DATETIME_NS if kind == SCHEMA_VALUE_DATETIMES else (MEMBER_I64 if exact else MEMBER_F64)
        var bytes = List[UInt8](length=8 * n, fill=UInt8(0))
        if exact:
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
            for k in range(n):  # small-loop(the value's elements, once per read)
                dst[unsafe_offset=k] = value.exact[k]
        elif kind == SCHEMA_VALUE_DATETIMES:
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
            for k in range(n):  # small-loop(the value's date-times, once per read)
                dst[unsafe_offset=k] = Int64(Int(value.numbers[k]))
        else:
            var dst = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
            var src = lent_f64_ptr(value)  # the caller's memory for a LENT view, else the value's own numbers
            for k in range(n):  # small-loop(the value's elements, once per read)
                dst[unsafe_offset=k] = src[unsafe_offset=k]
            _ = len(value.numbers)  # read through `src` above
        var cols = value.cols if kind != SCHEMA_VALUE_NUMBERS else 0
        var field = ResultArray(at.copy(), dtype, 1, n, 0, bytes^)
        if cols > 0:
            field = _shaped(field^, 2, n // cols, cols, 0)
        elif kind == SCHEMA_VALUE_NUMBERS:
            # a list / tuple of numbers: a LEAF listed in "@nesting" (core/result_store.mojo: its elements as a list /
            # tuple of numbers), never an array
            if as_tuple:
                nesting.as_tuple(at, n)
            else:
                nesting.as_list(at, n)
        fields.append(field^)
        return
    raise Error("TypeError: mojolearn core: a value of kind " + String(kind) + " has no RESULT form")


def answer_grid_candidates(keys: List[String], counts: List[Int], values: List[SchemaValue], choices: List[Int],
                           order: List[Int], candidates: Int, listed: Bool, mut fields: List[ResultArray],
                           mut nesting: ResultNesting) raises:
    """THE CANDIDATES AS VALUES (lane core-forms, B3; moved here from capi `_grid_candidate_values` by its audit so a
    native check drives it): `candidates` candidates of a grid whose entries are `keys` (entry j's parameter name),
    `counts` (its candidate list's length) and `values` (every entry's candidates back to back), from the call's
    0-based `choices` (candidates x entries: the position of the candidate's value in each entry's list, -1 for an entry
    of another dict) and `order` (the entries in the candidate's key order). One candidate (`listed` False): one field
    set per parameter name at the root; the list (`listed`): "<i>.<name>" per candidate i, "@nesting" a LIST at the
    root. Each value as given (`answer_value_fields`). Python's ParameterGrid[i]: {entries[j][0]: entries[j][1][row[j]]
    for j in order if row[j] >= 0} (python_capi `_grid_candidates`). Once per call; over the candidates and entries."""
    var entries = len(keys)
    var starts = List[Int](capacity=entries)
    var at = 0
    for j in range(entries):  # small-loop(the grid's entries)
        starts.append(at)
        at += counts[j] if j < len(counts) else 0
    if listed:
        nesting.as_list(String(""), candidates)
    for i in range(candidates):  # small-loop(the candidates the call answered, once per call)
        for q in range(len(order)):  # small-loop(the grid's entries, in the candidate's key order)
            var j = order[q]
            if j < 0 or j >= entries or i * entries + j >= len(choices):
                continue
            var pick = choices[i * entries + j]
            if pick < 0:
                continue  # (an entry of another dict)
            if starts[j] + pick >= len(values) or (j < len(counts) and pick >= counts[j]):
                raise Error("RuntimeError: mojolearn core: grid candidate " + String(i) + " picks value " + String(pick)
                    + " of entry '" + keys[j] + "', which holds " + String(counts[j] if j < len(counts) else 0))
            var path = answer_join(String(i), keys[j]) if listed else keys[j].copy()
            answer_value_fields(values[starts[j] + pick], path, False, fields, nesting)


def _scalar_dtype(code: Int) -> Int:
    """A presented scalar's dtype: int64 for an integer read, float64 for any other (Julia `_read_present`)."""
    if code == MEMBER_I32 or code == MEMBER_I64 or code == MEMBER_U8 or code == MEMBER_U32 or code == MEMBER_I8:
        return MEMBER_I64
    return MEMBER_F64


def _read_field(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, which: Int,
                item: Int, var at: String, kind: Int, rank: Int, e0: Int, e1: Int, e2: Int, code: Int,
                base: Int) raises -> ResultArray:
    """One read (the attribute, or its item `item` >= 0) as ONE field of its presented kind: TEXTS a TEXT rank 1 of its
    values as stored; BOOL the bytes as BOOL; SCALAR one int64 / float64; ARRAY `code` at `rank` with the extents
    (positions in the state's index base `base`). One copy, into the field's own bytes."""
    var attr = (schema_attribute_read(plan, record, state, e, which) if item < 0
                else schema_attribute_item(plan, record, state, e, which, item))
    if attr.none:
        return answer_none(at^)
    if kind == PRESENT_TEXTS or attr.text:
        return answer_read_texts(attr, at^)
    if kind == PRESENT_BOOL and rank == 0:
        # audit core-forms: a bool scalar (HMM monitor_converged_) is a BOOL rank 0, as Julia `_read_present` read it
        # (its bool test comes before its scalar test); was float64 1.0 / 0.0 here
        var flag = List[UInt8](length=1, fill=UInt8(0))
        schema_attribute_copy(attr, Int(flag.unsafe_ptr()), 1, MEMBER_U8)  # (Julia's read: uint8, then != 0)
        return answer_bool(at^, flag[0] != 0)
    if kind == PRESENT_SCALAR or rank == 0:
        var dtype = _scalar_dtype(code)
        var one = List[UInt8](length=8, fill=UInt8(0))
        schema_attribute_copy(attr, Int(one.unsafe_ptr()), 8, dtype)
        if base != 0 and e.attributes[which].positions:
            index_base_add(Int(one.unsafe_ptr()), 1, dtype, base)
        return ResultArray(at^, dtype, 0, 1, 0, one^)
    var count = e0 * (e1 if rank >= 2 else 1) * (e2 if rank >= 3 else 1)
    if kind == PRESENT_BOOL:
        var flags = List[UInt8](length=count, fill=UInt8(0))
        if count > 0:
            # audit core-forms: read as uint8 and each made 0 / 1, as Julia `_read_present` (`_DTYPE_U8`, then != 0)
            schema_attribute_copy(attr, Int(flags.unsafe_ptr()), count, MEMBER_U8)
            for b in range(count):  # small-loop(the attribute's flags, once per read)
                flags[b] = UInt8(1) if flags[b] != 0 else UInt8(0)
        return _shaped(ResultArray(at^, MEMBER_BOOL, rank, 0, 0, flags^), rank, e0, e1, e2)
    var width = member_dtype_bytes(code)
    var data = List[UInt8](length=count * width, fill=UInt8(0))
    if count > 0:
        schema_attribute_copy(attr, Int(data.unsafe_ptr()), len(data), code)
        if base != 0 and e.attributes[which].positions:
            index_base_add(Int(data.unsafe_ptr()), count, code, base)
    return _shaped(ResultArray(at^, code, rank, 0, 0, data^), rank, e0, e1, e2)


def answer_attribute_fields(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                            which: Int, base: Int, at: String, list_at: String, mut fields: List[ResultArray],
                            mut nesting: ResultNesting) raises:
    """Fitted attribute `which` AS PRESENTED (core/member_present.mojo `member_present_attribute`: the form every
    adapter read before laying the value out, Julia `_attribute_value` / `_read_present` / `_read_item`) at path `at`:
    None; a list (PRESENT_LIST) LISTed with each item "<at>.<i>" (an item None, a TEXT item one text or its texts, a U8
    item booleans, else a vector for one row and a matrix otherwise); an optional list of int64 items (None by item); a
    TEXT read a TEXT rank 1; booleans; a scalar int64 / float64; an array of the presented rank, extents and dtype.
    A state / container attribute is not this function's (the caller answers it as mojolearn_estimator_result does).
    `list_at`: the path a LIST answer is laid out at ("" the RESULT's root, for a top-level read; `at` inside a
    composed answer). Once per read."""
    var form = member_present_attribute(plan, record, state, e, which)
    var kind = form[0]
    if kind == PRESENT_NONE:
        fields.append(answer_none(at.copy()))
        return
    if kind == PRESENT_LIST or kind == PRESENT_OPTIONAL:
        var n = form[2]
        nesting.as_list(list_at, n)
        for i in range(n):  # small-loop(the list attribute's items, once per read)
            var path = answer_join(list_at, String(i))
            var item = schema_attribute_item(plan, record, state, e, which, i)
            if item.none or item.dtype == MEMBER_NONE:
                fields.append(answer_none(path^))
            elif kind == PRESENT_OPTIONAL:
                fields.append(_read_field(plan, record, state, e, which, i, path^, PRESENT_SCALAR, 0, 0, 0, 0,
                                          MEMBER_I64, base))
            elif item.text:
                var texts = _read_field(plan, record, state, e, which, i, path^, PRESENT_TEXTS, 1, 0, 0, 0,
                                        RESULT_DTYPE_TEXT, base)
                if texts.rows == 1 and e.attributes[which].dtype != MEMBER_F32:
                    # (one text: the text itself, as Julia's `_read_item`; lane w938a: but an item of a list of ARRAYS
                    # that a column of texts makes texts, an encoder's categories_[j], stays a list of its one text)
                    texts.rank = 0
                fields.append(texts^)
            else:
                var r = 1 if item.rows == 1 else 2
                var e0 = item.cols if item.rows == 1 else item.rows
                var item_kind = PRESENT_BOOL if item.dtype == MEMBER_U8 else PRESENT_ARRAY
                fields.append(_read_field(plan, record, state, e, which, i, path^, item_kind, r, e0, item.cols, 0,
                                          item.dtype, base))
        return
    fields.append(_read_field(plan, record, state, e, which, -1, at.copy(), kind, form[1], form[2], form[3], form[4],
                              form[5], base))
