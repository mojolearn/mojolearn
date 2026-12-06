# SPDX-License-Identifier: Apache-2.0
"""SHARED READING HELPERS OF THE TYPED FUNCTION ENTRIES (lane P3-F4 FN-SIGNAL, 2026-12-06; rewritten by audit P3-F4 onto
the function surface's settled mechanisms). Python-free, no state. Any typed function entry (image/fn_entry.mojo,
medimg/fn_entry.mojo, signal/fn_entry.mojo, neuralops/fn_entry.mojo, and any other lane's) may call these; they read
the ONE request layout of core/function_call.mojo and add no second one.

  FnArray / fn_array      an array argument: its address, its MEMBER dtype (the array's `dtype_pack` word for an array
                          taken as given), its rank and extents (the array's `rank_pack` word k and `extents_pack` words
                          k + 1 .. k + 8: audit-p3-f3b SN1, F9 SN7; this kit reads them as one block, so a schema gives
                          `"rank_pack": {"int": k}, "extents_pack": {"int": k + 1}`)
  fn_as_f32               an array taken as given as C-order float32 words: BORROWED when it already is, else cast ONCE
                          over the host's cores (core/admitted_input.mojo, the admission's own cast)
  fn_numbers              a list value lent by address (a number_list / int_list / union array form) as float64 words
  fn_given                a param's absent-value flag (the schema's `none_flag_word`: audit-p3-f3b SN5): True when the
                          caller gave a value, False for None. Never an in-band sentinel.
  fn_word_int             an int word a union form wrote (both forms the reader may write: the plain integer, or a
                          float64's bits; audit-p3-f3b `_word_int`)
  fn_text                 a TEXT value lent by address (the layout's `texts`)
  fn_table_call           one operation of the family's own table (the route row's companion entry)
  FnResult / fn_result_alloc / fn_result_mint
                          THE RESULT THE ENTRY MINTS (`entry_result`: audit-p3-f3b SN2 = F2a S10 = audit-p3-f7
                          SN-RESULT, the ONE mechanism for an output whose shape only the entry knows): the entry names
                          its fields (the schema's `"entry": true` outputs, in their order), allocates each once it knows
                          its shape, writes it, and mints the RESULT itself (core/result_store.mojo `result_mint`); the
                          call returns that handle. A field the entry does not allocate is absent from the RESULT (a
                          tuple member Python returns only for some values: lfilter's zf without zi).
  fn_shape_text           a shape as Python prints the tuple (core/tensor_view.mojo `shape_text`)

TOMBSTONE-NOTE (audit P3-F4, 2026-12-06): core/function_output_alloc.mojo (the lane's call-lent output allocator,
SHARED NEED X2 of p3-f4-RESULT.md) is deleted: a third output mechanism beside the sizing call and the entry-minted
RESULT. `FnResult` serves every use it had. FN_NONE_INT (None of an int packed as -2**63, an in-band sentinel a caller
could give) is deleted for `fn_given`. `fn_widen_u8_i32` (a 0 / 1 mask widened to int32) is deleted: masks are U8
fields (D1 / F9 SN5), as Python returns them.

CARE: every helper runs once per call (or once per array / field per call); the cast is parallel element tasks;
nothing here loops over elements serially. A field's bytes are allocated once and MOVED into the RESULT (no copy)."""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.admitted_input import admitted_cast_f32_words, admitted_f64_overflow_refuse
from core.cast_in import CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT
from core.tensor_view import shape_text
from core.result_store import ResultArray, result_mint

#: The MEMBER / MOJOLEARN dtype codes (core/member_abi.mojo; the ONE dtype table of audit-p3-f3a D1: U8 4, TEXT 5,
#: U32 9, C64 11 complex64 as interleaved float32 pairs, extents the logical shape).
comptime FN_F32 = 0
comptime FN_F64 = 1
comptime FN_I32 = 2
comptime FN_I64 = 3
comptime FN_U8 = 4
comptime FN_TEXT = 5
comptime FN_U32 = 9
comptime FN_C64 = 11
#: complex128 (interleaved float64 pairs): an input cast once to C64 where the function computes in float32; an output
#: only where Python returns complex128 itself (signal's zpk roots, Python's lists of complex numbers)
comptime FN_C128 = 12
#: The words of one rank + extents block: the rank (rank_pack), then FUNCTION_RANK_MAX extents (extents_pack).
comptime FN_SHAPE_WORDS = 9
#: The largest byte count of one entry field (2^47: past any memory a call can hold).
comptime FN_FIELD_MAX_BYTES = 140737488355328

comptime FnF32Ptr = MutPointer[Float32, MutUntrackedOrigin]
comptime FnF64Ptr = MutPointer[Float64, MutUntrackedOrigin]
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


def fn_array(a: FnIntPtr, q: FnIntPtr, address_slot: Int, rank_slot: Int, dtype_slot: Int) raises -> FnArray:
    """The array at address slot `address_slot`, its rank at int `rank_slot` (the array's rank_pack) and extents at
    ints `rank_slot + 1` .. (its extents_pack), its dtype at int `dtype_slot` (-1: float32, the call's cast). Not
    given: address 0, rank 0."""
    var address = a[address_slot]
    var dims = List[Int]()
    if address == 0:
        return FnArray(0, FN_F32, dims^)
    var rank = q[rank_slot]
    if rank < 0 or rank > FN_SHAPE_WORDS - 1:
        raise Error("RuntimeError: mojolearn core: a function entry's request gives an array of rank " + String(rank))
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        dims.append(q[rank_slot + 1 + k])
    var dtype = q[dtype_slot] if dtype_slot >= 0 else FN_F32
    return FnArray(address, dtype, dims^)


def fn_item_bytes(dtype: Int) -> Int:
    """The bytes of one element of a MEMBER dtype (0: not one an entry reads or writes)."""
    if dtype == FN_U8 or dtype == FN_TEXT:
        return 1
    if dtype == FN_F32 or dtype == FN_I32 or dtype == FN_U32:
        return 4
    if dtype == FN_F64 or dtype == FN_I64 or dtype == FN_C64:
        return 8
    if dtype == FN_C128:
        return 16
    return 0


def fn_cast_kind(dtype: Int) -> Int:
    """core/cast_in.mojo's kind of a MEMBER dtype."""
    if dtype == FN_F32 or dtype == FN_F64:
        return CAST_KIND_FLOAT
    if dtype == FN_U8 or dtype == FN_U32:
        return CAST_KIND_UNSIGNED
    return CAST_KIND_SIGNED


def fn_is_integer(dtype: Int) -> Bool:
    return dtype == FN_I32 or dtype == FN_I64 or dtype == FN_U8 or dtype == FN_U32


struct FnF32(Movable):
    """An array as C-order float32 words: `address` the caller's own (borrowed) or `held`'s. `held` is named again
    by the caller after the last launch that reads the address (AGENTS.md part 6)."""
    var address: Int
    var held: List[Float32]

    def __init__(out self, address: Int, var held: List[Float32]):
        self.address = address
        self.held = held^


def fn_as_f32(x: FnArray) raises -> FnF32:
    """`x` as C-order float32 words: the caller's buffer when it is float32 (the door borrows a C-order float32
    array), else ONE cast over the host's cores (the admission's `admitted_cast_f32_words`), the float64 overflow
    refused in the admission's one text."""
    if x.dtype == FN_F32:
        return FnF32(x.address, List[Float32]())
    var item = fn_item_bytes(x.dtype)
    if item == 0 or x.dtype == FN_C64 or x.dtype == FN_C128 or x.dtype == FN_TEXT:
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


def fn_numbers(address: Int, count: Int) -> List[Float64]:
    """A list value the call lends by address (float64 words; not given: address 0, no elements)."""
    var found = List[Float64](capacity=max(count, 0))
    if address == 0:
        return found^
    var src = FnF64Ptr(unsafe_from_address=address)
    for k in range(count):  # small-loop(one list value's elements: a per-axis parameter or a coefficient table)
        found.append(src[k])
    return found^


@always_inline
def fn_given(q: FnIntPtr, flag_slot: Int) -> Bool:
    """A param's absent-value flag (the schema's `none_flag_word`, audit-p3-f3b SN5: the reader writes 1.0 when a
    value was given and 0.0 for None): nonzero for the float 1.0's bits and for an Int64 1 alike."""
    return q[flag_slot] != 0


@always_inline
def fn_word_int(q: FnIntPtr, slot: Int) -> Int:
    """An int word a union form wrote. The schema reader writes a form's word as the plain float64 of its value today
    and as the bits of its Int64 after F1's S4: an Int64 of magnitude below 2**52 is the integer itself (no normal
    float64's bits are; 0.0 is 0 either way), anything else is a float64's bits (audit-p3-f3b `_word_int`)."""
    var raw = q[slot]
    if raw > -4503599627370496 and raw < 4503599627370496:
        return raw
    return Int(bitcast[DType.float64](Int64(raw)))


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


struct FnResult(Movable):
    """The fields of the RESULT one entry call mints (module note, `entry_result`). `names` / `dtypes` are the
    function's `"entry": true` outputs in the schema's order (`which` indexes them); `fields` the ones allocated in
    this call. A field's bytes never move once allocated (a ResultArray moved into `fields`, or `fields` grown, keeps
    its byte list's heap block), so the address `alloc` answers stays valid until `mint`."""
    var names: List[String]
    var dtypes: List[Int]
    var taken: List[Bool]
    var fields: List[ResultArray]

    def __init__(out self, var names: List[String], var dtypes: List[Int]):
        var n = len(names)
        self.names = names^
        self.dtypes = dtypes^
        self.taken = List[Bool](length=n, fill=False)
        self.fields = List[ResultArray](capacity=n)

    def named(mut self, var name: String, dtype: Int) -> Int:
        """One more field name (a list's per-item output, "<list>_<i>", whose count the call decides): its `which`."""
        self.names.append(name^)
        self.dtypes.append(dtype)
        self.taken.append(False)
        return len(self.names) - 1

    def alloc(mut self, which: Int, shape: List[Int]) raises -> Int:
        """Field `which` of shape `shape` (rank len(shape) 0 .. 8, row-major), its bytes uncleared (the entry writes
        every element, or clears them itself as the door's zeros do): the address of its first element."""
        if which < 0 or which >= len(self.names) or which >= len(self.dtypes):
            raise Error("RuntimeError: mojolearn core: a function entry names output " + String(which) + " of "
                + String(len(self.names)))
        if self.taken[which]:
            raise Error("RuntimeError: mojolearn core: a function entry allocates output '" + self.names[which]
                + "' twice")
        var rank = len(shape)
        if rank > FN_SHAPE_WORDS - 1:
            raise Error("ValueError: mojolearn core: output '" + self.names[which] + "' would have " + String(rank)
                + " dimensions; at most " + String(FN_SHAPE_WORDS - 1) + " are supported")
        var item = fn_item_bytes(self.dtypes[which])
        if item == 0:
            raise Error("RuntimeError: mojolearn core: output '" + self.names[which] + "' has dtype code "
                + String(self.dtypes[which]))
        var count = 1
        for k in range(rank):  # small-loop(the field's axes: at most 8)
            var n = shape[k]
            if n < 0 or (n > 0 and count > FN_FIELD_MAX_BYTES // (n * item)):
                raise Error("MemoryError: mojolearn core: output '" + self.names[which] + "' of shape "
                    + shape_text(shape) + " cannot be allocated")
            count *= n
        var rows = shape[0] if rank >= 1 else 1
        var cols = 0
        if rank >= 2:
            cols = 1
            for k in range(1, rank):  # small-loop(the field's axes: at most 8)
                cols *= shape[k]
        var field = ResultArray(self.names[which].copy(), self.dtypes[which], rank, rows, cols,
                                List[UInt8](unsafe_uninit_length=max(count * item, 8)))
        if rank > 2:
            field.shape = shape.copy()
        self.fields.append(field^)
        self.taken[which] = True
        return Int(self.fields[len(self.fields) - 1].data.unsafe_ptr())

    def mint(mut self) raises -> Int:
        """The RESULT handle of the fields allocated (moved, never copied); 0 when none was (the call keeps none)."""
        if len(self.fields) == 0:
            return 0
        var fields = List[ResultArray]()
        swap(fields, self.fields)
        return result_mint(-1, fields^)


def fn_result_alloc(at: Int, which: Int, shape: List[Int]) raises -> Int:
    """Field `which` of the entry's `FnResult` at address `at` (the entry lends its own FnResult's address to its
    helpers through its OWN copy of the request's address words, the slot the module names: the precedent of
    core/graph_fn_entry.mojo, audit-p3-f7)."""
    if at == 0:
        raise Error("RuntimeError: mojolearn core: a function entry lends no result fields")
    return MutPointer[FnResult, MutUntrackedOrigin](unsafe_from_address=at)[].alloc(which, shape)


def fn_own_addresses(aa: Int, na: Int, slot: Int, fields_at: Int) -> List[Int]:
    """The entry's own copy of the call's `na` address words (borrowed at `aa`) with word `slot` = the address of
    the entry's FnResult (`fields_at`). Once per call (na words)."""
    var src = FnIntPtr(unsafe_from_address=aa)
    var own = List[Int](length=max(na, 1), fill=0)
    for k in range(na):  # small-loop(the request's address words, once per call)
        own[k] = src[k]
    own[slot] = fields_at
    return own^


@always_inline
def fn_shape_text(dims: List[Int]) -> String:
    """A shape as Python prints the tuple (core/tensor_view.mojo `shape_text`, the doors' own). Refusals only."""
    return shape_text(dims)
