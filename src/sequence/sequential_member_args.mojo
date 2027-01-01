# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SEQUENTIAL MEMBER'S READING OF A CALL (lane NN2a2, 2026-12-07): the admit methods' values (grammar C59: the
reader's FINALS at `call.values`, the method's params in schema order), the array block (C54: `call.arrays`,
`call.array_ranks`, `call.array_shapes`, `call.array_dtypes`, the caller's words borrowed for the call) and the RESULT
fields a method appends (`call.result_sink`), read in place: nothing is copied and nothing is allocated to read them
(docs/plans/WIRE_WAVE1_CONTRACT.md A2-A3; the names are the contract's). The casts the door makes on the way in
(`admit_nd_f32`: a lengths vector, a classifier's class indices, a gradient) are made once a call into a list the
caller keeps, as the door's copy is made once a call.

Python-free. Every loop here is over one call's arguments (a rank, a handful of values) or one admission cast of
an input vector, never inside a fit's or a step's loop.
"""
from std.sys.info import size_of
from std.memory import bitcast
from core.abi.abi_core import MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.cast_in import CastIn, CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED
from core.result_array import ResultArray

comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _U16P = MutPointer[UInt16, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _I8P = MutPointer[Int8, MutUntrackedOrigin]
comptime _VP = MutPointer[SchemaValue, MutUntrackedOrigin]
comptime _RP = MutPointer[List[ResultArray], MutUntrackedOrigin]

#: THE ONE DTYPE TABLE's float16 / bfloat16 codes (core/member_abi.mojo; capi MOJOLEARN_DTYPE_F16 6, _BF16 7) and the
#: array dtype word's layout flag (capi MOJOLEARN_LAYOUT_COLUMN_MAJOR 256): the contract's words, kept here once
comptime SEQ_DTYPE_F16 = 6
comptime SEQ_DTYPE_BF16 = 7
comptime SEQ_LAYOUT_COLUMN_MAJOR = 256


@fieldwise_init
struct SeqArray(ImplicitlyCopyable, Movable):
    """Array `i` of the call's block, read in place: its data address (0: not given), MEMBER dtype, rank, the
    address of its row-major extents and whether it is column-major (a rank-2 array only)."""
    var data: Int
    var dtype: Int
    var rank: Int
    var extents: Int
    var column_major: Bool
    # lane w640b: the (length, batch, ...) X of a batch_first=False model, its first two extents swapped (the
    # member's `_x_block`): its cast reads it transposed (`seq_array_cast_in`); False for every other array
    var time_major: Bool

    def given(self) -> Bool:
        return self.data != 0

    def dim(self, k: Int) -> Int:
        if k < 0 or k >= self.rank or self.extents == 0:
            return 1
        return Int(_I64P(unsafe_from_address=self.extents)[unsafe_offset=k])

    def count(self) -> Int:
        var n = 1
        for k in range(self.rank):  # small-loop(the array's rank, at most 8)
            n *= self.dim(k)
        return n

    def rows(self) -> Int:
        """The first axis (a rank-0 array: 1)."""
        return self.dim(0) if self.rank > 0 else 1

    def row_width(self) -> Int:
        """The values a row holds (the product of every axis after the first)."""
        var n = 1
        for k in range(1, self.rank):  # small-loop(the array's rank, at most 8)
            n *= self.dim(k)
        return n


def seq_array(call: _CallP, i: Int) -> SeqArray:
    """Array `i` of the call's array block in the method's declared order (an absent optional array: not given).
    THE ONE READ of the block (the contract's words: a rename there is one line here)."""
    if i < 0 or i >= call[].array_count or call[].arrays == 0:
        return SeqArray(0, MEMBER_F32, 0, 0, False, False)
    var data = _IP(unsafe_from_address=call[].arrays)[unsafe_offset=i]
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=i]) if call[].array_ranks != 0 else 1
    var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=i]) if call[].array_dtypes != 0 else MEMBER_F32
    var extents = _IP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i] if call[].array_shapes != 0 else 0
    return SeqArray(data, word & 255, rank, extents, (word & SEQ_LAYOUT_COLUMN_MAJOR) != 0, False)


def seq_array_key(call: _CallP, i: Int) -> String:
    """The caller's name of array `i` (a method whose arrays are named: load_state_dict's mapping), "" for none."""
    if call[].array_keys == 0 or i < 0 or i >= call[].array_count:
        return String("")
    var at = _IP(unsafe_from_address=call[].array_keys)[unsafe_offset=i]
    if at == 0:
        return String("")
    var p = _U8P(unsafe_from_address=at)
    var bytes = List[UInt8]()
    var n = 0
    while p[unsafe_offset=n] != 0:  # small-loop(the bytes of one tensor name)
        bytes.append(p[unsafe_offset=n])
        n += 1
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def seq_cast_kind(dtype: Int) raises -> Tuple[Int, Int]:
    """(CAST_KIND_*, item size) of a MEMBER dtype code (core/cast_in.mojo's accepted element types)."""
    if dtype == MEMBER_F32:
        return (CAST_KIND_FLOAT, 4)
    if dtype == MEMBER_F64:
        return (CAST_KIND_FLOAT, 8)
    if dtype == SEQ_DTYPE_F16:
        return (CAST_KIND_FLOAT, 2)
    if dtype == MEMBER_I32:
        return (CAST_KIND_SIGNED, 4)
    if dtype == MEMBER_I64:
        return (CAST_KIND_SIGNED, 8)
    if dtype == MEMBER_I8:
        return (CAST_KIND_SIGNED, 1)
    if dtype == MEMBER_U8:
        return (CAST_KIND_UNSIGNED, 1)
    if dtype == MEMBER_U32:
        return (CAST_KIND_UNSIGNED, 4)
    raise Error("TypeError: Sequential reads bool, integer, float16, float32 or float64 arrays; got dtype code "
        + String(dtype))


def seq_array_cast_in(a: SeqArray, what: String) raises -> CastIn:
    """The array as the model entry's input record, read in place (the door's x snapshot): rows = its first axis,
    cols = the values of a row; a rank-2 column-major array through its strides; any other column-major array is
    refused as Python refuses a non-C-contiguous one."""
    if not a.given():
        raise Error("TypeError: " + what + " is required")
    var kind_size = seq_cast_kind(a.dtype)
    var item = kind_size[1]
    var rows = a.rows()
    var cols = a.row_width()
    if a.column_major:
        if a.rank != 2 or a.time_major:
            raise Error("ValueError: " + what + " of 3 or more dimensions must be C-contiguous")
        return CastIn(a.data, kind_size[0], item, rows, cols, item, rows * item)
    if a.time_major:
        # lane w640b: the caller's C-ordered (length, batch, inner) array, its extents swapped (batch, length, ...):
        # rows = batch, a row = length x inner, read as a stepped view (core/cast_in.mojo CastIn.stepped)
        var length = a.dim(1)
        var inner = cols // length
        return CastIn(a.data, kind_size[0], item, rows, cols, inner * item, item).stepped(length,
                                                                                         rows * inner * item)
    return CastIn(a.data, kind_size[0], item, rows, cols, cols * item, item)


def seq_array_dims_into(a: SeqArray, mut dims: List[Int]):
    """The array's shape into a list the caller keeps (cleared first)."""
    dims.clear()
    for k in range(a.rank):  # small-loop(the array's rank, at most 8)
        dims.append(a.dim(k))


@always_inline
def _element(a: SeqArray, k: Int) -> Float64:
    """Element k (row-major order of a C-ordered array; a column-major rank-2 array by its own order) as a float64."""
    var at = k
    if a.column_major and a.rank == 2:
        var r = a.dim(0)
        var c = a.dim(1)
        at = (k % c) * r + k // c
    if a.dtype == MEMBER_F32:
        return Float64(_F32P(unsafe_from_address=a.data)[unsafe_offset=at])
    if a.dtype == MEMBER_F64:
        return _F64P(unsafe_from_address=a.data)[unsafe_offset=at]
    if a.dtype == MEMBER_I32:
        return Float64(_I32P(unsafe_from_address=a.data)[unsafe_offset=at])
    if a.dtype == MEMBER_I64:
        return Float64(_I64P(unsafe_from_address=a.data)[unsafe_offset=at])
    if a.dtype == MEMBER_U8:
        return Float64(_U8P(unsafe_from_address=a.data)[unsafe_offset=at])
    if a.dtype == MEMBER_U32:
        return Float64(_U32P(unsafe_from_address=a.data)[unsafe_offset=at])
    if a.dtype == MEMBER_I8:
        return Float64(_I8P(unsafe_from_address=a.data)[unsafe_offset=at])
    # float16 (THE ONE DTYPE TABLE's code 6): its bits widened exactly
    return Float64(bitcast[DType.float16](_U16P(unsafe_from_address=a.data)[unsafe_offset=at]))


def seq_array_f32_into(a: SeqArray, mut dst: List[Float32], what: String) raises:
    """The door's `admit_nd_f32`: the array's values as one C-ordered float32 copy, into the caller's kept list
    (resized, its capacity kept: no allocation after the first call of that size). Once a call: the admission cast
    the door makes (a lengths vector, class indices, a gradient)."""
    if not a.given():
        raise Error("TypeError: " + what + " is required")
    _ = seq_cast_kind(a.dtype)  # the accepted element types, refused in words otherwise
    var n = a.count()
    dst.resize(n, Float32(0))
    var p = _F32P(unsafe_from_address=Int(dst.unsafe_ptr()))
    if a.dtype == MEMBER_F32 and not a.column_major:
        var src = _F32P(unsafe_from_address=a.data)
        for k in range(n):  # admission: the door's one cast copy of the input vector
            p[unsafe_offset=k] = src[unsafe_offset=k]
        return
    for k in range(n):  # admission: the door's one cast copy of the input vector
        p[unsafe_offset=k] = Float32(_element(a, k))


def seq_array_i32_into(a: SeqArray, mut dst: List[Int32], what: String) raises:
    """An integer array as C-ordered int32 words (the door's `<i4` admission of a graph's edge index), into the
    caller's kept list. A float array is refused as the door's typed admission refuses it."""
    if not a.given():
        raise Error("TypeError: " + what + " is required")
    if a.dtype == MEMBER_F32 or a.dtype == MEMBER_F64 or a.dtype == SEQ_DTYPE_F16:
        raise Error("TypeError: graph: " + what + " must be an integer array")
    var n = a.count()
    dst.resize(n, Int32(0))
    for k in range(n):  # admission: the door's one typed copy of the edge index
        dst[k] = Int32(Int(_element(a, k)))


# ---------------------------------------------------------------------------------------------------------------
# the values of an admit method (C59): the reader's FINALS in the method's order, read in place


@always_inline
def seq_value_kind(call: _CallP, k: Int) -> Int:
    """The kind of value k (NONE past the given count: a param the schema defaults to None)."""
    if call[].values == 0 or k >= call[].value_count:
        return SCHEMA_VALUE_NONE
    return _VP(unsafe_from_address=call[].values)[unsafe_offset=k].kind


def seq_value_none(call: _CallP, k: Int) -> Bool:
    return seq_value_kind(call, k) == SCHEMA_VALUE_NONE


def seq_value_int(call: _CallP, k: Int, name: String, low: Int) raises -> Int:
    """An exact int >= low (a bool and a float are not ints), the door's `_integer` with its range words."""
    if seq_value_kind(call, k) != SCHEMA_VALUE_INT:
        raise Error("TypeError: " + name + " must be an integer")
    var v = Int(_VP(unsafe_from_address=call[].values)[unsafe_offset=k].integer)
    if v < low:
        raise Error("ValueError: " + name + " must be an integer >= " + String(low))
    return v


def seq_value_float(call: _CallP, k: Int, name: String) raises -> Float64:
    """Python's float() of an int, float or bool."""
    var kind = seq_value_kind(call, k)
    ref v = _VP(unsafe_from_address=call[].values)[unsafe_offset=k]
    if kind == SCHEMA_VALUE_INT:
        return Float64(Int(v.integer))
    if kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
        return v.number
    raise Error("TypeError: " + name + " must be a number")


def seq_value_truthy(call: _CallP, k: Int) -> Bool:
    """Python's bool() of value k (None: False)."""
    var kind = seq_value_kind(call, k)
    if kind == SCHEMA_VALUE_NONE:
        return False
    ref v = _VP(unsafe_from_address=call[].values)[unsafe_offset=k]
    if kind == SCHEMA_VALUE_INT:
        return v.integer != 0
    if kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
        return v.number != 0.0
    if kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    return True


def seq_value_text(call: _CallP, k: Int, name: String) raises -> String:
    """A str value (C58's empty / NUL refusals already ran for a path)."""
    if seq_value_kind(call, k) != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: " + name + " must be a str")
    return _VP(unsafe_from_address=call[].values)[unsafe_offset=k].text.copy()


def seq_value_at(call: _CallP, k: Int) -> _VP:
    """Value k in place (the caller checked its kind first)."""
    return _VP(unsafe_from_address=call[].values + k * size_of[SchemaValue]())


def seq_value_handles(call: _CallP, k: Int) -> List[Int]:
    """The C state handles of an ESTIMATOR / ESTIMATOR_LIST value (empty: None). Once per container call."""
    var out = List[Int]()
    var kind = seq_value_kind(call, k)
    if kind != SCHEMA_VALUE_ESTIMATOR and kind != SCHEMA_VALUE_ESTIMATOR_LIST:
        return out^
    ref v = _VP(unsafe_from_address=call[].values)[unsafe_offset=k]
    for j in range(len(v.handles)):  # small-loop(the handles of one argument, at most six branches)
        out.append(Int(v.handles[j]))
    return out^


# ---------------------------------------------------------------------------------------------------------------
# the RESULT fields of a method (C55 "data" outputs: appended to `call.result_sink`)


def seq_result_append(call: _CallP, var field: ResultArray) raises:
    if call[].result_sink == 0:
        raise Error("RuntimeError: mojolearn core: a Sequential method's RESULT has no sink")
    _RP(unsafe_from_address=call[].result_sink)[].append(field^)


def seq_result_shaped(var name: String, dtype: Int, shape: List[Int], var data: List[UInt8]) -> ResultArray:
    """A RESULT field of any rank (rank 0-2 the field's rows / cols; 3-8 its extents in `shape`: core/result_store.mojo
    ResultArray)."""
    var rank = len(shape)
    var rows = shape[0] if rank > 0 else 1
    var cols = 0
    if rank >= 2:
        cols = 1
        for k in range(1, rank):  # small-loop(the field's rank, at most 8)
            cols *= shape[k]
    var field = ResultArray(name^, dtype, rank, rows, cols, data^)
    if rank > 2:
        field.shape = shape.copy()
    return field^
