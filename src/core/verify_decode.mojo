# SPDX-License-Identifier: Apache-2.0
"""THE CORE VERIFY'S VALUE READERS (lane w55-fn-verify-tables, 2026-12-13): the three records of a verify lane that
the packed layout does not read field by field, read by hand: a lane's VALUE (a `SchemaValue` in every form the
generated tables wrote one: a pair helper's, a tuple of numbers, an array, exact integers, texts, a dict, a tree,
bytes), an ARRAY (`VerifyArray`: key, dtype, extents, bytes) and a REFERENCE to earlier makes (`VerifyRef`).

WHERE THEY SIT. A unit's verify table is PACKED ROWS (core/packed_rows.mojo; was about 52,000 lines of statements
building each lane, compiled into 21 units), and since lane w591 run-time data (verify_table_<unit>.rows beside the
packaged models, read by core/verify_data.mojo: compiled into no library). The generated decoder
core/verify_lane_decode.mojo (tools/ops/gen_verify_table.py, from tools/ops/packed_rows.py `Layout` over
core/verify_types.mojo) reads a lane's fields and calls these three for the fields of these types (the layout's
CUSTOM structs); tools/ops/gen_verify_table.py `pack_value` / `pack_array` / `pack_ref` write what they read, form
for form. Compiled into the front only (core/core_verify.mojo `_built`), where every lane runs.

THE VALUE BUILDERS (`_integers_value`, `_texts_value`, `_dict_value`, `_tree_value`) were one copy in each of the 21
generated tables; they are here once.

Cost: once per lane per verify run; nothing here is on a product call path. Serial by nature: one lane's row is one
stream. No state."""
from core.packed_rows import PackedReader
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)
from core.schema_bytes_value import schema_bytes_value_hex
from core.verify_types import VerifyArray, VerifyRef

comptime _WORDS = "mojolearn core verify: "

#: THE VALUE FORMS (tools/ops/gen_verify_table.py VALUE_FORMS holds the same numbers; beside each, the expression the
#: generated statements held)
comptime VERIFY_VALUE_INT = 0          # SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(i), String(""))          (`_ki`)
comptime VERIFY_VALUE_FLOAT = 1        # SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))                    (`_kf`)
comptime VERIFY_VALUE_BOOL = 2         # SchemaValue(SCHEMA_VALUE_BOOL, 1.0 | 0.0, String(""))             (`_kb`)
comptime VERIFY_VALUE_TEXT = 3         # SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text)                         (`_kt`)
comptime VERIFY_VALUE_NONE = 4         # SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))                   (`_kn`)
comptime VERIFY_VALUE_NUMBERS = 5      # SchemaValue(numbers)
comptime VERIFY_VALUE_ARRAY = 6        # SchemaValue(SCHEMA_VALUE_ARRAY, numbers, cols, List[String]())
comptime VERIFY_VALUE_INTEGERS = 7     # _integers_value(exact)
comptime VERIFY_VALUE_TEXTS = 8        # _texts_value(items)
comptime VERIFY_VALUE_DICT = 9         # _dict_value(keys, numbers, texts)
comptime VERIFY_VALUE_TREE = 10        # _tree_value(exact, numbers, texts)
comptime VERIFY_VALUE_BYTES = 11       # schema_bytes_value_hex(items)
comptime VERIFY_VALUE_ZEROS = 12       # SchemaValue(List[Float64](length=n, fill=0.0))
comptime VERIFY_VALUE_ZERO_ARRAY = 13  # SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](length=n, fill=0.0), 0, ...)
comptime VERIFY_VALUE_SHAPED = 14      # _shaped_value(numbers, exact, shape, dtype)  (lane w560-array-params)


def _shaped_value(var numbers: List[Float64], var exact: List[Int64], var shape: List[Int], dtype: Int) -> SchemaValue:
    """An array of a stated SHAPE (any rank) and ELEMENT TYPE (MOJOLEARN_DTYPE_*; lane w560-array-params): kind ARRAY,
    its float64 views in C order, its exact integers for an integer dtype, `shape` and `elem_dtype` set, which the
    verify's C values pass as the strided descriptor an adapter passes for a caller's array (core/verify_c.mojo
    `add`), so the C library decodes it as it decodes theirs. `cols` the last extent of a rank of 2 or more."""
    var rank = len(shape)
    var cols = shape[rank - 1] if rank >= 2 else 0
    var whole = SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, cols, List[String]())
    whole.exact = exact^
    whole.shape = shape^
    whole.elem_dtype = dtype
    return whole^


def _exact(mut r: PackedReader) raises -> List[Int64]:
    """A counted list of exact integers (the reader's `next_ints`, as Int64)."""
    var words = r.next_ints()
    var values = List[Int64](capacity=max(len(words), 1))
    for k in range(len(words)):  # small-loop(the elements of one lane value)
        values.append(Int64(words[k]))
    return values^


def _zeros(mut r: PackedReader) raises -> List[Float64]:
    """n zeros from their count (never negative: a table of another generator is refused in words)."""
    var n = r.next_int()
    if n < 0:
        raise Error("RuntimeError: " + _WORDS + "a packed lane holds a zero vector of " + String(n)
            + " elements (an internal error: the parts of this library are of different builds; please report it)")
    return List[Float64](length=n, fill=0.0)


def _integers_value(var values: List[Int64]) -> SchemaValue:
    """An INTEGERS value as the C library decodes MOJOLEARN_VALUE_INTEGERS (a vector: float64 views, `exact`)."""
    var views = List[Float64](capacity=max(len(values), 1))
    for k in range(len(values)):  # small-loop(the elements of one case value)
        views.append(Float64(values[k]))
    var whole = SchemaValue(views^)
    whole.exact = values^
    return whole^


def _texts_value(var values: List[String]) -> SchemaValue:
    """A TEXTS value as the C library decodes MOJOLEARN_VALUE_TEXTS (kind TEXT, joined by the unit separator,
    `texts`)."""
    var joined = String("")
    for k in range(len(values)):  # small-loop(the items of one case value)
        if k > 0:
            joined += chr(31)
        joined += values[k]
    var listed = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
    listed.texts = values^
    return listed^


def _dict_value(var keys: List[String], var numbers: List[Float64], var texts: List[String]) -> SchemaValue:
    """A DICT value of text keys: `keys`, their numbers (NaN for a None or a text) and their texts ("" for a number),
    as the C library decodes MOJOLEARN_VALUE_DICT with text values (ABI 13); no keys: numeric keys then values."""
    var d = SchemaValue(SCHEMA_VALUE_DICT, numbers^, 0, keys^)
    d.texts = texts^
    return d^


def _tree_value(var exact: List[Int64], var numbers: List[Float64], var texts: List[String]) -> SchemaValue:
    """A TREE value as the C library decodes MOJOLEARN_VALUE_TREE (core/member_param_tree.mojo): its n nodes
    pre-order, `exact` 2n words (kind | children << 8, then an INT's value), `numbers` and `texts` n each."""
    var t = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var n = len(numbers)
    t.kind = 16
    t.exact = exact^
    t.numbers = numbers^
    t.texts = texts^
    t.integer = Int64(n)
    t.number = Float64(n)
    return t^


def verify_value_decode(mut r: PackedReader, owner: String) raises -> SchemaValue:
    """One SchemaValue of a lane: its form word (VERIFY_VALUE_*), then the form's cells. `owner` is the layout
    decoders' common argument (unused: a lane's value names no owner)."""
    var form = r.next_int()
    if form == VERIFY_VALUE_INT:
        return SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(r.next_int()), String(""))
    if form == VERIFY_VALUE_FLOAT:
        return SchemaValue(SCHEMA_VALUE_FLOAT, r.next_float(), String(""))
    if form == VERIFY_VALUE_BOOL:
        if r.next_flag():
            return SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String(""))
        return SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String(""))
    if form == VERIFY_VALUE_TEXT:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, r.next_text())
    if form == VERIFY_VALUE_NONE:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    if form == VERIFY_VALUE_NUMBERS:
        return SchemaValue(r.next_floats())
    if form == VERIFY_VALUE_ARRAY:
        var numbers = r.next_floats()
        var cols = r.next_int()
        return SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, cols, List[String]())
    if form == VERIFY_VALUE_INTEGERS:
        return _integers_value(_exact(r))
    if form == VERIFY_VALUE_TEXTS:
        return _texts_value(r.next_texts())
    if form == VERIFY_VALUE_DICT:
        var keys = r.next_texts()
        var numbers = r.next_floats()
        var texts = r.next_texts()
        return _dict_value(keys^, numbers^, texts^)
    if form == VERIFY_VALUE_TREE:
        var exact = _exact(r)
        var numbers = r.next_floats()
        var texts = r.next_texts()
        return _tree_value(exact^, numbers^, texts^)
    if form == VERIFY_VALUE_BYTES:
        return schema_bytes_value_hex(r.next_texts())
    if form == VERIFY_VALUE_ZEROS:
        return SchemaValue(_zeros(r))
    if form == VERIFY_VALUE_ZERO_ARRAY:
        return SchemaValue(SCHEMA_VALUE_ARRAY, _zeros(r), 0, List[String]())
    if form == VERIFY_VALUE_SHAPED:
        var numbers = r.next_floats()
        var exact = _exact(r)
        var extents = r.next_ints()
        var dtype = r.next_int()
        if len(extents) < 1 or len(extents) > 8:
            raise Error("RuntimeError: " + _WORDS + "a packed lane holds an array of rank " + String(len(extents))
                + " (an internal error: the parts of this library are of different builds; please report it)")
        var shape = List[Int](capacity=len(extents))
        for k in range(len(extents)):  # small-loop(the axes of one lane value: at most eight)
            shape.append(Int(extents[k]))
        return _shaped_value(numbers^, exact^, shape^, dtype)
    raise Error("RuntimeError: " + _WORDS + "a packed lane holds a value of form " + String(form)
        + " (an internal error: the parts of this library are of different builds; please report it)")


def _part(mut r: PackedReader) raises -> List[UInt8]:
    """One part of an array's bytes: a flag (1: the part is a pool entry, shared by the lanes of its group), then
    the bytes cell or the reference to it."""
    if r.next_flag():
        var entry = r.next_pooled()
        return entry.next_bytes()
    return r.next_bytes()


def verify_array_decode(mut r: PackedReader, owner: String) raises -> VerifyArray:
    """One VerifyArray: its key, its dtype word, its extents (a counted list) and its bytes, in PARTS (their count
    first: a string constant of the tree holds at most about 180,000 characters, so a larger array is written in
    parts; nearly every array is one part, moved as it is read)."""
    var key = r.next_text()
    var dtype = r.next_int()
    var shape = _exact(r)
    var parts = r.next_int()
    if parts == 1:
        return VerifyArray(key^, dtype, shape^, _part(r))
    var bytes = List[UInt8]()
    for p in range(parts):  # small-loop(the parts of one large lane array: two or three)
        var part = _part(r)
        for k in range(len(part)):  # small-loop(the bytes of one part, once per lane run)
            bytes.append(part[k])
    return VerifyArray(key^, dtype, shape^, bytes^)


def verify_ref_decode(mut r: PackedReader, owner: String) raises -> VerifyRef:
    """One VerifyRef: its param, whether it is a list, the makes it names and their names."""
    var param = r.next_text()
    var is_list = r.next_flag()
    var makes = r.next_ints()
    var names = r.next_texts()
    return VerifyRef(param^, is_list, makes^, names^)
