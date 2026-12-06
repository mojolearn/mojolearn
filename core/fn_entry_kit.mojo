# SPDX-License-Identifier: Apache-2.0
"""THE TYPED FUNCTION ENTRIES' SHARED WORDS (lane P3-F4 FN-SIGNAL, 2026-12-06): what every typed function entry of
this lane (image/fn_entry.mojo, medimg/fn_entry.mojo, signal/fn_entry.mojo, neuralops/fn_entry.mojo) reads from the
generic call's descriptor request (core/function_call.mojo) the same way. Python-free, no state.

  FnArray / fn_array          an array argument: its address, its MEMBER dtype (the call's dtype word for an array
                              taken as given), its rank and extents (the call's SHAPE PACK: SHARED NEED X1 of
                              p3-f4-RESULT.md: int k the rank, ints k+1 .. k+8 the extents)
  fn_as_f32 / fn_as_f64       the array as C-order float32 / float64 words: BORROWED when it already is, else cast
                              ONCE over the host's cores (core/admitted_input.mojo, the admission's own cast), the
                              float64 overflow refused in the admission's one text
  fn_numbers                  a list value lent by address (a number_list / int_list param) as float64 words
  fn_table_call               one operation of the family's own table (the route row's companion entry)
  fn_shape_text               a shape as Python prints the tuple: "(3,)", "(2, 3)"

CARE: every helper runs once per call (or once per array per call); the casts are the admission's parallel row
tasks; nothing here loops over elements serially."""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.admitted_input import (
    admitted_cast_f32_words, admitted_cast_f64, admitted_f64_overflow_refuse, ADMITTED_ALL_FINITE,
)
from core.cast_in import CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

#: The MEMBER dtype codes an array taken as given may carry (core/member_abi.mojo; U8 needs SHARED NEED X4).
comptime FN_F32 = 0
comptime FN_F64 = 1
comptime FN_I32 = 2
comptime FN_I64 = 3
comptime FN_U8 = 4
#: The words of one shape pack: the rank, then FUNCTION_RANK_MAX extents.
comptime FN_SHAPE_WORDS = 9
#: None of an int param packed as an Int64 (the schema's "none" for an int that may be None).
comptime FN_NONE_INT = -9223372036854775808

comptime FnF32Ptr = MutPointer[Float32, MutUntrackedOrigin]
comptime FnF64Ptr = MutPointer[Float64, MutUntrackedOrigin]
comptime FnI64Ptr = MutPointer[Int64, MutUntrackedOrigin]
comptime FnIntPtr = MutPointer[Int, MutUntrackedOrigin]


struct FnArray(Copyable, Movable):
    """One array argument as the call lends it: `address` 0 when not given."""
    var address: Int
    var dtype: Int
    var dims: List[Int]

    def __init__(out self, address: Int, dtype: Int, var dims: List[Int]):
        self.address = address
        self.dtype = dtype
        self.dims = dims^

    def given(self) -> Bool:
        return self.address != 0

    def rank(self) -> Int:
        return len(self.dims)

    def count(self) -> Int:
        var n = 1
        for a in range(len(self.dims)):  # small-loop(the array's axes: at most 8)
            n *= self.dims[a]
        return n


def fn_array(a: FnIntPtr, q: FnIntPtr, address_slot: Int, shape_slot: Int, dtype_slot: Int) raises -> FnArray:
    """The array at address slot `address_slot`, its shape from the shape pack at int `shape_slot`, its dtype from
    int `dtype_slot` (-1: float32, the call's cast). Not given: address 0, rank 0."""
    var address = a[address_slot]
    var dims = List[Int]()
    if address == 0:
        return FnArray(0, FN_F32, dims^)
    var rank = q[shape_slot]
    if rank < 0 or rank > FN_SHAPE_WORDS - 1:
        raise Error("RuntimeError: mojolearn core: a function entry's request gives an array of rank " + String(rank))
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        dims.append(q[shape_slot + 1 + k])
    var dtype = q[dtype_slot] if dtype_slot >= 0 else FN_F32
    return FnArray(address, dtype, dims^)


def fn_item_bytes(dtype: Int) -> Int:
    if dtype == FN_U8:
        return 1
    if dtype == FN_F32 or dtype == FN_I32:
        return 4
    if dtype == FN_F64 or dtype == FN_I64:
        return 8
    return 0


def fn_cast_kind(dtype: Int) -> Int:
    """core/cast_in.mojo's kind of a MEMBER dtype."""
    if dtype == FN_F32 or dtype == FN_F64:
        return CAST_KIND_FLOAT
    if dtype == FN_U8:
        return CAST_KIND_UNSIGNED
    return CAST_KIND_SIGNED


def fn_is_integer(dtype: Int) -> Bool:
    return dtype == FN_I32 or dtype == FN_I64 or dtype == FN_U8


struct FnF32(Movable):
    """An array as C-order float32 words: `address` the caller's own (borrowed) or `held`'s. `held` is named again
    by the caller after the last launch that reads the address (AGENTS.md part 6)."""
    var address: Int
    var held: List[Float32]

    def __init__(out self, address: Int, var held: List[Float32]):
        self.address = address
        self.held = held^


struct FnF64(Movable):
    var address: Int
    var held: List[Float64]

    def __init__(out self, address: Int, var held: List[Float64]):
        self.address = address
        self.held = held^


def fn_as_f32(x: FnArray) raises -> FnF32:
    """`x` as C-order float32 words: the caller's buffer when it is float32 (the door borrows a C-order float32
    array), else ONE cast over the host's cores (the admission's `admitted_cast_f32_words`), the float64 overflow
    refused in the admission's one text."""
    if x.dtype == FN_F32:
        return FnF32(x.address, List[Float32]())
    var item = fn_item_bytes(x.dtype)
    if item == 0:
        raise Error("TypeError: mojolearn core: an array of dtype code " + String(x.dtype) + " is not accepted "
            + "(float32, float64, int32, int64 and uint8 arrays are)")
    var n = x.count()
    var held = List[Float32](unsafe_uninit_length=max(n, 1))
    if n > 0:
        var status = admitted_cast_f32_words(x.address, item, item, n, 1, item, fn_cast_kind(x.dtype),
                                             FnF32Ptr(unsafe_from_address=Int(held.unsafe_ptr())))
        if status >= 0:
            admitted_f64_overflow_refuse(status)
    var address = Int(held.unsafe_ptr())
    return FnF32(address, held^)


def fn_as_f64(x: FnArray) raises -> FnF64:
    """`x` as C-order float64 words: borrowed when float64, else widened once over the host's cores."""
    if x.dtype == FN_F64:
        return FnF64(x.address, List[Float64]())
    var item = fn_item_bytes(x.dtype)
    if item == 0:
        raise Error("TypeError: mojolearn core: an array of dtype code " + String(x.dtype) + " is not accepted "
            + "(float32, float64, int32, int64 and uint8 arrays are)")
    var n = x.count()
    var held = List[Float64](unsafe_uninit_length=max(n, 1))
    if n > 0:
        admitted_cast_f64(x.address, item, item, n, 1, item, fn_cast_kind(x.dtype),
                          FnF64Ptr(unsafe_from_address=Int(held.unsafe_ptr())))
    var address = Int(held.unsafe_ptr())
    return FnF64(address, held^)


def fn_numbers(address: Int, count: Int) -> List[Float64]:
    """A list value the call lends by address (float64 words; a param's None: address 0, an empty list)."""
    var out = List[Float64](capacity=max(count, 0))
    if address == 0:
        return out^
    var src = FnF64Ptr(unsafe_from_address=address)
    for k in range(count):  # small-loop(one list value's elements: a per-axis parameter or a coefficient table)
        out.append(src[k])
    return out^


@always_inline
def fn_f64_of(q: FnIntPtr, slot: Int) -> Float64:
    """An int slot read as the float64 bits it holds (a float word packed into an int slot)."""
    return bitcast[DType.float64](Int64(q[slot]))


def fn_table_call(call_address: Int, operation: Int, addresses: List[Int], ints: List[Int],
                  floats: List[Float64]) raises -> Int:
    """One operation of the family's own table: the entry the route row lends at `call_address` (the address of a
    `NativeDescriptorCall` the plan keeps). Its refusal propagates in its own words."""
    if call_address == 0:
        raise Error("RuntimeError: mojolearn core: a function entry's request names no family table (its route row"
            + " lends none)")
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=call_address)[0]
    return native_descriptor_call(call, operation, addresses, ints, floats)


def fn_text(address: Int, length: Int) raises -> String:
    """A TEXT value the call lends by address (its UTF-8 bytes and their count: the layout's `texts`), copied once
    (the form of core/transport_header.mojo). Address 0 or no bytes: the empty text."""
    if address == 0 or length <= 0:
        return String("")
    var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=address), length=length)
    return String(from_utf8=bytes)


def fn_widen_u8_i32(src: Int, dst: Int, n: Int):
    """`n` uint8 words at `src` widened to int32 words at `dst` (a 0/1 mask a kernel writes as bytes, returned
    through the function surface as int32 until it carries uint8 outputs: SHARED NEED X4). Contiguous element
    tasks over the host's cores (core/host_predict_threads.mojo's grain); the words do not depend on the split."""
    if n <= 0:
        return
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def _part(t: Int) {imm src, imm dst, imm n, imm chunk}:
        var s = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # this task's elements
            d[i] = Int32(s[i])

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def fn_shape_text(dims: List[Int]) -> String:
    """A shape as Python prints the tuple. Refusals only."""
    if len(dims) == 1:
        return "(" + String(dims[0]) + ",)"
    var text = String("(")
    for a in range(len(dims)):  # small-loop(the shape's axes, refusal only)
        text += (", " if a > 0 else "") + String(dims[a])
    return text + ")"
