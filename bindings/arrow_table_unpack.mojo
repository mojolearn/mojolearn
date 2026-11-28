# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of Arrow tables and columns: pyarrow and Polars inputs (lane
dataframe-1, 2026-11-28; AGENTS.md "Data-interchange protocols at the
boundary", Andrew 2026-11-25).

A pyarrow `Table`, `RecordBatch`, `ChunkedArray` or numeric `Array`, or a
Polars `DataFrame` or `Series`, is admitted where a pandas DataFrame or
Series is: the classical admission walk (bindings/classical_pandas_door.mojo
`_classical_admit`) and the array readers (bindings/sequential_inputs_door.mojo
`sequential_input`, bindings/classical_arrays_door.mojo `classical_input`)
ask `arrow_table_kind` ONLY where they refused the value before, after every
existing exact-type test failed. A NumPy array, a mojolearn Array, a buffer,
a list or a pandas object never reaches this module: their admission does
the same compares as before.

  1. admission by exact class before any call: the class of the value IS the
     class `sys.modules[<module>].<name>` holds (two C dictionary lookups per
     candidate, no attribute hook; pyarrow and Polars are never imported);
  2. ONE protocol call per input: `__arrow_c_stream__()` (Table,
     ChunkedArray, Polars DataFrame and Series) or `__arrow_c_array__()`
     (RecordBatch, Array), the Arrow PyCapsule interface (pyarrow 14 and
     later, Polars 1.0 and later); an error it raises is propagated as the
     Python error it is;
  3. the ArrowArrayStream, ArrowSchema and ArrowArray structs are read as
     words (the C data interface ABI, 64-bit pointers; the struct layouts are
     in bindings/arrow_c_data_unpack.mojo). A stream's record batches are
     pulled with its own `get_next` (held, the GIL held) and MOVED into this
     capture (a bitwise copy, as the C stream interface allows), so they are
     released here after the copy; the stream and an `__arrow_c_array__`
     export are released by their capsules' destructors;
  4. the values are copied ONCE, in row tasks across the host's cores, into a
     fresh C-order array of the promoted dtype of its columns
     (core/arrow_table_plan.mojo): rows x cols for a table, rows for a
     column. Arrow is columnar, so a row-major matrix is always a copy; no
     Arrow buffer is retained after the call.

Formats admitted: boolean, int8 .. uint64, float16 .. float64 columns. A
dictionary (categorical), text, temporal, nested or null column is refused
by name with its format; a Polars LazyFrame is refused with the call that
runs it.
"""

from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from bindings.py_balanced import py_call, py_type, py_item
from bindings.py_attr import py_attr
from bindings.py_cpython_table import cpython_table
from bindings.cpython_borrowed_unpack import borrowed_type_word
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_array_storage_door import native_scratch_bytes
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.sequential_keys_unpack import sequential_keys
from providers.python.array_layout_boundary_pack import native_shape_pack
from core.arrow_table_plan import (
    ArrowFormat, ArrowPiece, ArrowTablePlan, arrow_format, arrow_format_is_struct, arrow_text, arrow_table_write,
)

comptime _Words = MutPointer[Int, MutUntrackedOrigin]
# int (*get_schema)(ArrowArrayStream*, ArrowSchema*), int (*get_next)(ArrowArrayStream*, ArrowArray*)
comptime _ArrowStreamCall = def(Int, Int) thin abi("C") -> Int32
# const char* (*get_last_error)(ArrowArrayStream*)
comptime _ArrowStreamError = def(Int) thin abi("C") -> Int
# void (*release)(T*) of an ArrowSchema or ArrowArray
comptime _ArrowRelease = def(Int) thin abi("C") -> NoneType

# What `arrow_table_kind` answers.
comptime ARROW_NONE = 0
comptime ARROW_STREAM_TABLE = 1   # pyarrow Table, Polars DataFrame: rows x cols
comptime ARROW_STREAM_COLUMN = 2  # pyarrow ChunkedArray, Polars Series: rows
comptime ARROW_ARRAY_TABLE = 3    # pyarrow RecordBatch: rows x cols
comptime ARROW_ARRAY_COLUMN = 4   # a numeric pyarrow Array: rows
comptime ARROW_LAZY = 5           # a Polars LazyFrame: refused with `.collect()`

# ArrowArrayStream words
comptime _STREAM_GET_SCHEMA = 0
comptime _STREAM_GET_NEXT = 1
comptime _STREAM_LAST_ERROR = 2
comptime _STREAM_RELEASE = 3
# ArrowSchema words (9)
comptime _SCHEMA_WORDS = 9
comptime _SCHEMA_FORMAT = 0
comptime _SCHEMA_NAME = 1
comptime _SCHEMA_N_CHILDREN = 4
comptime _SCHEMA_CHILDREN = 5
comptime _SCHEMA_DICTIONARY = 6
comptime _SCHEMA_RELEASE = 7
# ArrowArray words (10)
comptime _ARRAY_WORDS = 10
comptime _ARRAY_LENGTH = 0
comptime _ARRAY_NULL_COUNT = 1
comptime _ARRAY_OFFSET = 2
comptime _ARRAY_N_BUFFERS = 3
comptime _ARRAY_N_CHILDREN = 4
comptime _ARRAY_BUFFERS = 5
comptime _ARRAY_CHILDREN = 6
comptime _ARRAY_RELEASE = 8

def _class_word(modules: PyObjectPtr, module_name: String, name: String) raises -> Int:
    """The word of `sys.modules[module_name].<name>` read by C dict lookups
    (no attribute hook, nothing imported), or 0 when absent. The lookup of
    bindings/classical_pandas_door.mojo `_pd_class_word`, which this module
    cannot import (that module imports this one)."""
    var t = cpython_table()
    var module_key = PythonObject(module_name)
    var module = t[].PyDict_GetItem(modules, module_key._obj_ptr)
    if not module:
        return 0
    var fields = t[].PyModule_GetDict(module)
    if not fields:
        t[].PyErr_Clear()  # not a module: the class is absent
        return 0
    var name_key = PythonObject(name)
    var cls = t[].PyDict_GetItem(fields, name_key._obj_ptr)
    if not cls:
        return 0
    return Int(cls)


def arrow_table_kind(value: PythonObject) raises -> Int:
    """What Arrow input `value` is (ARROW_*), by its exact class; ARROW_NONE
    for anything else. Called only where the old admission refused `value`,
    so it costs an admitted NumPy, Array, buffer, list or pandas input
    nothing."""
    var modules = cpython_table()[].PyImport_GetModuleDict()
    if not modules:
        return ARROW_NONE
    var word = borrowed_type_word(value._obj_ptr)
    if word == 0:
        return ARROW_NONE
    if word == _class_word(modules, "polars.dataframe.frame", "DataFrame"):
        return ARROW_STREAM_TABLE
    if word == _class_word(modules, "polars.series.series", "Series"):
        return ARROW_STREAM_COLUMN
    if word == _class_word(modules, "polars.lazyframe.frame", "LazyFrame"):
        return ARROW_LAZY
    if word == _class_word(modules, "pyarrow.lib", "Table"):
        return ARROW_STREAM_TABLE
    if word == _class_word(modules, "pyarrow.lib", "RecordBatch"):
        return ARROW_ARRAY_TABLE
    if word == _class_word(modules, "pyarrow.lib", "ChunkedArray"):
        return ARROW_STREAM_COLUMN
    # The numeric pyarrow Array classes, admitted as one column.
    for class_name in ["BooleanArray", "Int8Array", "Int16Array", "Int32Array", "Int64Array", "UInt8Array", "UInt16Array", "UInt32Array", "UInt64Array", "HalfFloatArray", "FloatArray", "DoubleArray"]:  # small-loop(the twelve admitted numeric pyarrow Array classes)
        if word == _class_word(modules, "pyarrow.lib", class_name):
            return ARROW_ARRAY_COLUMN
    return ARROW_NONE


def arrow_table_refuse_lazy(name: String) raises:
    """The refusal of a Polars LazyFrame: a query, not data."""
    raise Error("TypeError: mojolearn: " + name + " is a Polars LazyFrame, a query that has not run; "
                + "pass the DataFrame it produces (`frame.collect()`)")


struct ArrowTableCapture(Movable):
    """What one Arrow input exports, held until its values are copied:
    the plan (core/arrow_table_plan.mojo), the capsules and protocol results
    (`keep`), the record batches moved out of a stream (`moved`, 10 words
    each) and the stream's schema (`schema`, 9 words). `release()` runs every
    release callback this capture owns and drops the capsules, whose
    destructors release the stream or the `__arrow_c_array__` export."""
    var plan: ArrowTablePlan
    var keep: List[PythonObject]
    var moved: List[Int]
    var schema: List[Int]
    var schema_live: Bool

    def __init__(out self):
        self.plan = ArrowTablePlan()
        self.keep = List[PythonObject]()
        self.moved = List[Int]()
        self.schema = List[Int](length=_SCHEMA_WORDS, fill=0)
        self.schema_live = False

    def release(mut self):
        var base = Int(self.moved.unsafe_ptr())
        for k in range(len(self.moved) // _ARRAY_WORDS):  # driver-loop: over the record batches this capture moved out of the stream
            var array = base + k * _ARRAY_WORDS * 8
            var words = _Words(unsafe_from_address=array)
            if words[_ARRAY_RELEASE] != 0:
                var callback = MutPointer[_ArrowRelease, MutUntrackedOrigin](unsafe_from_address=array + _ARRAY_RELEASE * 8)[0]
                callback(array)
        self.moved = List[Int]()
        if self.schema_live:
            var schema = Int(self.schema.unsafe_ptr())
            if _Words(unsafe_from_address=schema)[_SCHEMA_RELEASE] != 0:
                var callback = MutPointer[_ArrowRelease, MutUntrackedOrigin](unsafe_from_address=schema + _SCHEMA_RELEASE * 8)[0]
                callback(schema)
            self.schema_live = False
        self.keep = List[PythonObject]()


def _capsule_address(capsule: PythonObject, var capsule_name: String, name: String, method: String) raises -> Int:
    """The struct address a PyCapsule of the Arrow PyCapsule interface holds,
    after checking its name."""
    var t = cpython_table()
    var at = Int(capsule_name.as_c_string_slice().unsafe_ptr())
    if Int(t[].PyCapsule_IsValid(capsule._obj_ptr, at)) == 0:
        raise Error("TypeError: mojolearn: " + name + "'s " + method + " returned no '" + capsule_name + "' capsule")
    var address = Int(t[].PyCapsule_GetPointer(capsule._obj_ptr, at))
    if address == 0:
        raise Python().cpython().unsafe_get_error()
    _ = capsule_name^
    return address


def _protocol(value: PythonObject, method: String, name: String) raises -> PythonObject:
    """The bound protocol method of an admitted exact class."""
    try:
        return py_attr(value, method)
    except:
        raise Error("TypeError: mojolearn: " + name + " has no " + method + " (the Arrow PyCapsule interface); "
                    + "pyarrow 14 or later and Polars 1.0 or later export it")


def _stream_refusal(stream: Int, code: Int, name: String) raises -> String:
    """A stream callback's failure as the text of its error: its own message
    when the stream gives one, else its errno code. (The text, not an Error:
    a raising function may not return one, build round 5.)"""
    var text = String()
    var words = _Words(unsafe_from_address=stream)
    if words[_STREAM_LAST_ERROR] != 0:
        var last_error = MutPointer[_ArrowStreamError, MutUntrackedOrigin](unsafe_from_address=stream + _STREAM_LAST_ERROR * 8)[0]
        text = arrow_text(last_error(stream), 512)
    if text.byte_length() == 0:
        text = "error code " + String(code)
    return "ValueError: mojolearn: reading " + name + " through its Arrow stream failed: " + text


def _column_format(schema: Int, column: Int, name: String) raises -> ArrowFormat:
    """The numeric format of one column's ArrowSchema, or its refusal."""
    var s = _Words(unsafe_from_address=schema)
    var label = String(" column ") + String(column)
    var column_name = arrow_text(s[_SCHEMA_NAME], 64)
    if column_name.byte_length() > 0:
        label += " ('" + column_name + "')"
    if s[_SCHEMA_DICTIONARY] != 0:
        raise Error("TypeError: mojolearn: " + name + label + " is an Arrow dictionary (categorical) column; "
                    + "numeric input takes boolean, integer or floating columns")
    var format = arrow_format(s[_SCHEMA_FORMAT])
    if not format.valid():
        raise Error("TypeError: mojolearn: " + name + label + " has Arrow format '" + arrow_text(s[_SCHEMA_FORMAT], 16)
                    + "'; numeric input takes boolean ('b'), integer ('c' 'C' 's' 'S' 'i' 'I' 'l' 'L') or "
                    + "floating ('e' 'f' 'g') columns")
    return format^


def _add_piece(mut plan: ArrowTablePlan, array: Int, format: ArrowFormat, rows: Int, parent_offset: Int,
               column: Int, start: Int, name: String) raises:
    """One column chunk (`array`, a primitive ArrowArray: validity and data
    buffers) as a piece of `rows` values from `parent_offset` (a struct
    parent's offset, which applies to its children)."""
    var a = _Words(unsafe_from_address=array)
    if a[_ARRAY_N_BUFFERS] != 2:
        raise Error("TypeError: mojolearn: " + name + " column " + String(column) + " is an Arrow array with "
                    + String(a[_ARRAY_N_BUFFERS]) + " buffers (2 expected)")
    var offset = a[_ARRAY_OFFSET]
    if offset < 0 or a[_ARRAY_LENGTH] < parent_offset + rows:
        raise Error("TypeError: mojolearn: " + name + " column " + String(column)
                    + " is an Arrow array shorter than its record batch")
    var buffers = _Words(unsafe_from_address=a[_ARRAY_BUFFERS])
    # null_count 0: no nulls whatever the validity buffer holds; -1 (not
    # computed by the producer) or more: read the validity bitmap.
    var validity = 0 if a[_ARRAY_NULL_COUNT] == 0 else buffers[0]
    var data = buffers[1]
    if data == 0 and rows > 0:
        raise Error("TypeError: mojolearn: " + name + " column " + String(column) + " has no Arrow data buffer")
    plan.add(ArrowPiece(rows, offset + parent_offset, validity, data, format, column, start))


def arrow_table_read(mut capture: ArrowTableCapture, value: PythonObject, kind: Int, name: String) raises:
    """Export `value` (its `arrow_table_kind` is `kind`) through the Arrow
    PyCapsule interface and plan its columns into `capture.plan`. The caller
    calls `capture.release()` when its copy is done, on success and on
    error."""
    if kind == ARROW_LAZY:
        arrow_table_refuse_lazy(name)
    var b = native_loaded_module("builtins")
    var table = kind == ARROW_STREAM_TABLE or kind == ARROW_ARRAY_TABLE
    var schema = 0
    var arrays = List[Int]()
    if kind == ARROW_STREAM_TABLE or kind == ARROW_STREAM_COLUMN:
        # the protocol call: the input exports one ArrowArrayStream
        var capsule = py_call(_protocol(value, "__arrow_c_stream__", name))
        capture.keep.append(capsule)
        var stream = _capsule_address(capsule, "arrow_array_stream", name, "__arrow_c_stream__")
        var s = _Words(unsafe_from_address=stream)
        if s[_STREAM_RELEASE] == 0 or s[_STREAM_GET_SCHEMA] == 0 or s[_STREAM_GET_NEXT] == 0:
            raise Error("TypeError: mojolearn: " + name + "'s Arrow stream is already released")
        schema = Int(capture.schema.unsafe_ptr())
        var get_schema = MutPointer[_ArrowStreamCall, MutUntrackedOrigin](unsafe_from_address=stream + _STREAM_GET_SCHEMA * 8)[0]
        var code = Int(get_schema(stream, schema))
        if code != 0:
            raise Error(_stream_refusal(stream, code, name))
        capture.schema_live = True
        var get_next = MutPointer[_ArrowStreamCall, MutUntrackedOrigin](unsafe_from_address=stream + _STREAM_GET_NEXT * 8)[0]
        var scratch = List[Int](length=_ARRAY_WORDS, fill=0)
        var at = Int(scratch.unsafe_ptr())
        var words = _Words(unsafe_from_address=at)
        while True:  # driver-loop: over the record batches of the input's Arrow stream
            for w in range(_ARRAY_WORDS):  # small-loop(the ten words of one ArrowArray)
                words[w] = 0
            code = Int(get_next(stream, at))
            if code != 0:
                raise Error(_stream_refusal(stream, code, name))
            if words[_ARRAY_RELEASE] == 0:
                break  # a released array marks the end of the stream
            # Moved: this capture owns the batch now (released in release()).
            for w in range(_ARRAY_WORDS):  # small-loop(the ten words of one ArrowArray)
                capture.moved.append(words[w])
        _ = scratch^
        var base = Int(capture.moved.unsafe_ptr())
        for k in range(len(capture.moved) // _ARRAY_WORDS):  # driver-loop: over the moved record batches
            arrays.append(base + k * _ARRAY_WORDS * 8)
    else:
        # the protocol call: the input exports one ArrowSchema and ArrowArray
        var pair = py_call(_protocol(value, "__arrow_c_array__", name))
        capture.keep.append(pair)
        if py_type(pair) is not b.tuple or len(pair) != 2:
            raise Error("TypeError: mojolearn: " + name + "'s __arrow_c_array__ did not return two capsules")
        schema = _capsule_address(pair[0], "arrow_schema", name, "__arrow_c_array__")
        var array = _capsule_address(pair[1], "arrow_array", name, "__arrow_c_array__")
        if _Words(unsafe_from_address=schema)[_SCHEMA_RELEASE] == 0 or _Words(unsafe_from_address=array)[_ARRAY_RELEASE] == 0:
            raise Error("TypeError: mojolearn: " + name + "'s Arrow export is already released")
        arrays.append(array)
    var sw = _Words(unsafe_from_address=schema)
    var formats = List[ArrowFormat]()
    if table:
        if not arrow_format_is_struct(sw[0]):
            raise Error("TypeError: mojolearn: " + name + " exports Arrow format '" + arrow_text(sw[0], 16)
                        + "', not a record batch of columns")
        var count = sw[_SCHEMA_N_CHILDREN]
        if count < 1 or sw[_SCHEMA_CHILDREN] == 0:
            raise Error("ValueError: mojolearn: " + name + " has no columns")
        var children = _Words(unsafe_from_address=sw[_SCHEMA_CHILDREN])
        for j in range(count):  # driver-loop: over the input's column schemas (feature-sized)
            formats.append(_column_format(children[j], j, name))
        capture.plan.rank = 2
        capture.plan.cols = count
    else:
        formats.append(_column_format(schema, 0, name))
        capture.plan.rank = 1
        capture.plan.cols = 1
    for j in range(len(formats)):  # driver-loop: over the input's column formats (feature-sized)
        capture.plan.column_format(formats[j])
    var start = 0
    for k in range(len(arrays)):  # driver-loop: over the input's record batches
        var a = _Words(unsafe_from_address=arrays[k])
        var rows = a[_ARRAY_LENGTH]
        if rows < 0 or a[_ARRAY_OFFSET] < 0:
            raise Error("TypeError: mojolearn: " + name + " is an Arrow array of negative length or offset")
        if table:
            if a[_ARRAY_N_CHILDREN] != capture.plan.cols or (capture.plan.cols > 0 and a[_ARRAY_CHILDREN] == 0):
                raise Error("TypeError: mojolearn: " + name + "'s Arrow record batch does not match its schema")
            if a[_ARRAY_NULL_COUNT] != 0 and a[_ARRAY_N_BUFFERS] >= 1 and _Words(unsafe_from_address=a[_ARRAY_BUFFERS])[0] != 0:
                raise Error("TypeError: mojolearn: " + name + " holds null rows (a null record); "
                            + "missing values are admitted in floating columns only (as NaN)")
            var children = _Words(unsafe_from_address=a[_ARRAY_CHILDREN])
            for j in range(capture.plan.cols):  # driver-loop: over the batch's column arrays (feature-sized)
                _add_piece(capture.plan, children[j], formats[j], rows, a[_ARRAY_OFFSET], j, start, name)
        else:
            _add_piece(capture.plan, arrays[k], formats[0], rows, 0, 0, start, name)
        start += rows
    capture.plan.rows = start


def arrow_table_fill(capture: ArrowTableCapture, destination: Int, letter: String, width: Int, name: String) raises:
    """Copy the planned values into `destination` (capture.plan.count() items
    of kind `letter` and `width` bytes), the GIL released, row tasks across
    the host's cores."""
    if capture.plan.count() == 0:
        return
    with GILReleased(Python()):
        arrow_table_write(capture.plan, destination, letter, width, name)


def arrow_table_shape(capture: ArrowTableCapture) -> List[Int]:
    """(rows, cols) of a table, (rows,) of a column."""
    var shape = List[Int]()
    shape.append(capture.plan.rows)
    if capture.plan.rank == 2:
        shape.append(capture.plan.cols)
    return shape^


def arrow_table_rows(value: PythonObject, kind: Int, name: String) raises -> Int:
    """The rows of an Arrow input, read off its export (no value is
    copied), with the refusals of `arrow_table_read`."""
    var capture = ArrowTableCapture()
    var rows = 0
    try:
        arrow_table_read(capture, value, kind, name)
        rows = capture.plan.rows
    finally:
        capture.release()
    return rows


def arrow_table_ndarray(value: PythonObject, kind: Int, context: PythonObject, name: String) raises -> PythonObject:
    """`value` (an Arrow input, `arrow_table_kind` `kind`) as ONE fresh C-order
    ndarray of its columns' promoted dtype (NumPy connected): rows x cols for
    a table, rows for a column."""
    var nk = sequential_keys()
    var capture = ArrowTableCapture()
    var result = PythonObject(None)
    try:
        arrow_table_read(capture, value, kind, name)
        var width = capture.plan.itemsize
        var storage = native_scratch_bytes(capture.plan.count() * width)
        var destination = native_buffer_address(storage) if capture.plan.count() > 0 else 0
        arrow_table_fill(capture, destination, capture.plan.letter, width, name)
        var dtype = py_item(py_item(context, nk[].k_numeric_dtypes), Python.tuple(capture.plan.letter, width))
        result = py_call(py_item(context, nk[].k_ndarray), native_shape_pack(arrow_table_shape(capture)),
                         dtype=dtype, buffer=storage)
    finally:
        capture.release()
    return result


def arrow_array_typestr(letter: String, itemsize: Int) -> String:
    """The mojolearn Array dtype (an install without NumPy) holding a
    promoted Arrow dtype: its own where Array has it, else the next wider
    one (int16 as int32; uint64 as float64, as a list's uint64 beside a
    signed integer is promoted), a boolean as its "<u1" bytes."""
    if letter == "f":
        return "<f2" if itemsize == 2 else ("<f4" if itemsize == 4 else "<f8")
    if letter == "i":
        return "<i1" if itemsize == 1 else ("<i4" if itemsize <= 4 else "<i8")
    if letter == "u":
        return "<u1" if itemsize == 1 else ("<u2" if itemsize == 2 else ("<u4" if itemsize == 4 else "<f8"))
    return "<u1"
