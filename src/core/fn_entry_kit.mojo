# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  (fn_given and fn_word_int, a param's none flag and a union form's int word, are in core/fn_words.mojo: a leaf
  any function entry imports without this kit's admission and cast closure; lane w520-s3a)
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
  FnResult.notice         a notice on the RESULT the entry mints (audit-p3-f1b ONE LIST row 2: the reserved fields
                          "notices" / "notice_categories", core/result_store.mojo `result_notices_append`; categories
                          1 UserWarning, 2 RuntimeWarning, 3 UndefinedMetricWarning), raised by the adapter as Python's
  field_f64 / field_i64 / field_vector / field_matrix / field_text / field_bytes / fields_mint
                          ONE FIELD AT A TIME, for an entry that builds its fields as whole values (survival's log-rank
                          tests, the scorecard): the same RESULT, the same store (lane W2-CORE folded
                          core/entry_result_fields.mojo, lane audit-p3-f2b's, into this kit: ONE set of helpers)

TOMBSTONE-NOTE (audit P3-F4, 2026-12-06): core/function_output_alloc.mojo (the lane's call-lent output allocator,
SHARED NEED X2 of p3-f4-RESULT.md) is deleted: a third output mechanism beside the sizing call and the entry-minted
RESULT. `FnResult` serves every use it had. FN_NONE_INT (None of an int packed as -2**63, an in-band sentinel a caller
could give) is deleted for `fn_given`. `fn_widen_u8_i32` (a 0 / 1 mask widened to int32) is deleted: masks are U8
fields (D1 / F9 SN5), as Python returns them.

CARE: every helper runs once per call (or once per array / field per call); the cast is parallel element tasks;
nothing here loops over elements serially. A field's bytes are allocated once and MOVED into the RESULT (no copy).

FROZEN (lane w1371, 2026-12-31): every typed function entry imports this file (270 files, nearly every function
unit), so one line of code here rebuilds all of them. A NEW CAPABILITY NEVER GOES HERE: it is a free function over
`FnResult`, `FnArray` or a field, in a leaf beside this file (core/fn_result_<topic>.mojo, core/fn_array_<topic>.mojo)
that imports this one and is imported by the entries that use it, as core/fn_words.mojo and core/device_lent.mojo
(`LentAnswers`) are. A method is added to a struct here only when it must touch what no function outside can (the
destructor was one). tools/tests/test_fn_entry_kit_frozen.py holds this file's names and imports."""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.admitted_input_nd import admitted_cast_nd_f32
from core.cast_in import CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT, CAST_KIND_BOOL
from core.member_dtypes import MEMBER_F16, MEMBER_BOOL, MEMBER_U16, MEMBER_U64  # (a leaf member_abi imports already)
from core.tensor_view import shape_text
from core.host_parallel import host_parallelize  # lane w641 (T12): fn_result_widen_f64's pass
from core.result_store import ResultArray, result_field_free, result_mint, result_item_bytes, result_notices_append, result_shaped
from core.member_dtypes import MEMBER_F64, MEMBER_I64, member_dtype_bytes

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


@always_inline
def fn_ints(address: Int) -> FnIntPtr:
    """A request's int words at an address: the call's, or those of a list an entry hands another function (lane w813)."""
    return FnIntPtr(unsafe_from_address=address)


@always_inline
def fn_floats(address: Int) -> FnF64Ptr:
    """Its float words, likewise."""
    return FnF64Ptr(unsafe_from_address=address)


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
    var address = a[unsafe_offset=address_slot]
    var dims = List[Int]()
    if address == 0:
        return FnArray(0, FN_F32, dims^)
    var rank = q[unsafe_offset=rank_slot]
    if rank < 0 or rank > FN_SHAPE_WORDS - 1:
        raise Error("RuntimeError: mojolearn core: a function entry's request gives an array of rank " + String(rank))
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        dims.append(q[unsafe_offset=rank_slot + 1 + k])
    var dtype = q[unsafe_offset=dtype_slot] if dtype_slot >= 0 else FN_F32
    return FnArray(address, dtype, dims^)


def fn_item_bytes(dtype: Int) -> Int:
    """The bytes of one element of a MEMBER dtype, THE ONE DTYPE TABLE (core/member_abi.mojo `member_dtype_bytes`: C128
    16 included, audit-p3-f4 S-SIG-4); 0: not one an entry reads or writes."""
    if dtype < 0:
        return 0
    return member_dtype_bytes(dtype)


def fn_cast_kind(dtype: Int) -> Int:
    """core/cast_in.mojo's kind of a MEMBER dtype: float16 / 32 / 64 FLOAT, bool BOOL, the unsigned integers UNSIGNED,
    the signed ones SIGNED. (Audit w653a: float16, bool, uint16 and uint64 read SIGNED before, so `fn_as_f32` read a
    float16 array's bits as int16 values, a bool as an integer and a uint16 / uint64 sign-extended; the four reals and
    uint8 / uint32 answer as before.)"""
    if dtype == FN_F32 or dtype == FN_F64 or dtype == MEMBER_F16:
        return CAST_KIND_FLOAT
    if dtype == MEMBER_BOOL:
        return CAST_KIND_BOOL
    if dtype == FN_U8 or dtype == FN_U32 or dtype == MEMBER_U16 or dtype == MEMBER_U64:
        return CAST_KIND_UNSIGNED
    return CAST_KIND_SIGNED


def fn_is_integer(dtype: Int) -> Bool:
    return dtype == FN_I32 or dtype == FN_I64 or dtype == FN_U8 or dtype == FN_U32


struct FnF32(Movable):
    """An array as C-order float32 words: `address` the caller's own (borrowed) or `held`'s. `held` is named again
    by the caller after the last launch that reads the address (AGENTS.md part 6). `finite`: the pass that wrote `held`
    found every word finite (False for the caller's own words, which no pass read)."""
    var address: Int
    var held: List[Float32]
    var finite: Bool

    def __init__(out self, address: Int, var held: List[Float32], finite: Bool = False):
        self.address = address
        self.held = held^
        self.finite = finite


def fn_as_f32(x: FnArray) raises -> FnF32:
    """`x` as C-order float32 words: the caller's buffer when it is float32 (the door borrows a C-order float32
    array), else ONE cast over the host's cores (`fn_strided_f32`)."""
    if x.dtype == FN_F32:
        return FnF32(x.address, List[Float32]())
    var dims: List[Int] = [x.count()]
    var steps: List[Int] = [1]
    return fn_strided_f32(x, dims, steps)


def fn_strided_f32(x: FnArray, dims: List[Int], steps: List[Int]) raises -> FnF32:
    """`x`'s elements read as an array of `dims` (at least one axis) with `steps` elements between neighbours of each
    axis (0: one value for the whole axis), as C-order float32 words of their own: ONE pass over the host's cores (the
    admission's `admitted_cast_nd_f32`), the float64 overflow refused in the admission's one text, a NaN kept."""
    var item = fn_item_bytes(x.dtype)
    if item == 0 or x.dtype == FN_C64 or x.dtype == FN_C128 or x.dtype == FN_TEXT:
        raise Error("TypeError: mojolearn core: an array of dtype code " + String(x.dtype) + " is not accepted "
            + "(float32, float64, int32, int64 and uint8 arrays are)")
    var n = 1
    var bytes = List[Int](capacity=len(dims))
    for k in range(len(dims)):  # small-loop(the axes read)
        n *= dims[k]
        bytes.append(steps[k] * item)
    var held = List[Float32](unsafe_uninit_length=max(n, 1))
    var address = Int(held.unsafe_ptr())
    var finite = admitted_cast_nd_f32(x.address, dims, bytes, item, fn_cast_kind(x.dtype),
                                      FnF32Ptr(unsafe_from_address=address))
    return FnF32(address, held^, finite)


def fn_numbers(address: Int, count: Int) -> List[Float64]:
    """A list value the call lends by address (float64 words; not given: address 0, no elements)."""
    var found = List[Float64](capacity=max(count, 0))
    if address == 0:
        return found^
    var src = FnF64Ptr(unsafe_from_address=address)
    for k in range(count):  # small-loop(one list value's elements: a per-axis parameter or a coefficient table)
        found.append(src[unsafe_offset=k])
    return found^


def fn_lent[dtype: DType](address: Int, count: Int) -> Span[Scalar[dtype], MutUntrackedOrigin]:
    """(lane w805) The `count` numbers a request lends by address, as a view that knows its length; none where the address is 0. The
    one place where an entry over views makes a pointer of an array's address: what lent it outlives the call."""
    var given = address != 0 and count > 0
    return Span[Scalar[dtype], MutUntrackedOrigin](
        unsafe_ptr=MutPointer[Scalar[dtype], MutUntrackedOrigin](unsafe_from_address=address if given else 8),
        length=count if given else 0)


def fn_copy_words(dst: Span[UInt64, MutUntrackedOrigin], src: Span[UInt64, MutUntrackedOrigin]) raises:
    """(lane w805) One view's 64-bit words into another of the same length, no overlap: one memcpy."""
    if len(dst) != len(src):
        raise Error("RuntimeError: mojolearn core: a copy between views of " + String(len(src)) + " and " + String(len(dst))
                    + " words")
    if len(src) > 0:
        unsafe_memcpy(dest=dst.unsafe_ptr(), src=src.unsafe_ptr(), count=len(src))


def fn_table_call(call_address: Int, operation: Int, addresses: List[Int], ints: List[Int],
                  floats: List[Float64]) raises -> Int:
    """One operation of the family's own table: the entry the route row lends at `call_address` (the address of a
    `NativeDescriptorCall` the plan keeps). Its refusal propagates in its own words."""
    if call_address == 0:
        raise Error("RuntimeError: mojolearn core: a function entry's request names no family table (its route row"
            + " lends none)")
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=call_address)[unsafe_offset=0]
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
    # the notices this call raised (THE ONE LIST row 2), in order: joined into the RESULT at `mint`
    var notice_texts: List[String]
    var notice_categories: List[Int]

    def __init__(out self, var names: List[String], var dtypes: List[Int]):
        var n = len(names)
        self.names = names^
        self.dtypes = dtypes^
        self.taken = List[Bool](length=n, fill=False)
        self.fields = List[ResultArray](capacity=n)
        self.notice_texts = List[String]()
        self.notice_categories = List[Int]()

    def __deinit__(deinit self):
        """The device words of the fields no RESULT took: of a call refused after the run that wrote its answers there
        (core/device_lent.mojo `LentAnswers.give`), whose queue has drained. `mint` leaves none (one length test)."""
        for k in range(len(self.fields)):  # small-loop(the fields of a call that minted no RESULT)
            result_field_free(self.fields[k])

    def drop_last(mut self):
        """The last field made is no answer of this call: it goes, its device words with it."""
        if len(self.fields) > 0:
            var last = self.fields.pop()
            result_field_free(last)

    def notice(mut self, category: Int, var text: String):
        """A notice of this call (Python's warning: category 1 UserWarning, 2 RuntimeWarning, 3 UndefinedMetricWarning),
        kept on the RESULT the entry mints (the reserved fields "notices" / "notice_categories"). Once per notice."""
        self.notice_texts.append(text^)
        self.notice_categories.append(category)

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
        # (lane core-owed-d) the one field body (core/result_store.mojo `result_shaped`): a (B, 0) field holds no
        # element (`is_zero_width()`), as f5_field's (was read as a vector of B elements out of the 8-byte placeholder)
        self.fields.append(result_shaped(self.names[which].copy(), self.dtypes[which], shape,
                                         List[UInt8](unsafe_uninit_length=max(count * item, 8))))
        self.taken[which] = True
        return Int(self.fields[len(self.fields) - 1].data.unsafe_ptr())

    def alloc_ints(mut self, which: Int, shape: List[Int], values: List[Int]) raises:
        """(lane w805) `alloc` of an int64 field whose few values the host has: them, in order."""
        var to = fn_lent[DType.int64](self.alloc(which, shape), len(values))
        for k in range(len(values)):  # small-loop(a count, a rank, a shape)
            to[k] = Int64(values[k])

    def widen(mut self, which: Int) raises:
        """Field `which`, written as float32 or complex64, answered as float64 or complex128, each word exactly: the
        answer to a caller's float64 input (`fn_result_widen_f64`). One parallel pass, once per call."""
        _widened(self, which)

    def mint(mut self) raises -> Int:
        """The RESULT handle of the fields allocated (moved, never copied) and the notices raised; 0 when there is
        neither (the call keeps none)."""
        if len(self.fields) == 0 and len(self.notice_texts) == 0:
            return 0
        var fields = List[ResultArray]()
        swap(fields, self.fields)
        result_notices_append(fields, self.notice_texts, self.notice_categories)
        return result_mint(-1, fields^)


def fn_field_dims(field: ResultArray) -> List[Int]:
    """A field's shape."""
    if field.rank > 2:
        return field.shape.copy()
    var dims = List[Int]()
    if field.rank > 0:
        dims.append(field.rows)
    if field.rank > 1:
        dims.append(field.cols)
    return dims^


def fn_result_alloc(at: Int, which: Int, shape: List[Int]) raises -> Int:
    """Field `which` of the entry's `FnResult` at address `at` (the entry lends its own FnResult's address to its
    helpers through its OWN copy of the request's address words, the slot the module names: the precedent of
    core/graph_fn_entry.mojo, audit-p3-f7)."""
    if at == 0:
        raise Error("RuntimeError: mojolearn core: a function entry lends no result fields")
    return MutPointer[FnResult, MutUntrackedOrigin](unsafe_from_address=at)[].alloc(which, shape)


def fn_result_widen_f64(at: Int, which: Int) raises:
    """lane w641 (T12 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): field `which` of the entry's `FnResult` at
    `at`, allocated and written as float32, answered as float64 (each word widened exactly: SciPy's ndimage answers a
    float64 input in float64; the arithmetic stays the float32 body's). One parallel pass over the field, once per
    call, only when the caller's input was float64."""
    if at == 0:
        raise Error("RuntimeError: mojolearn core: a function entry lends no result fields")
    MutPointer[FnResult, MutUntrackedOrigin](unsafe_from_address=at)[].widen(which)


def _widened(mut res: FnResult, which: Int) raises:
    """`FnResult.widen`'s body."""
    var name = res.names[which].copy()
    for k in range(len(res.fields)):  # small-loop(the fields allocated in this call: one or two)
        var pairs = res.fields[k].dtype == FN_C64  # (lane w813: complex64 as complex128, word by word)
        if res.fields[k].name == name and (res.fields[k].dtype == FN_F32 or pairs):
            # (lane w695) the field's element count (`ResultArray.count`: rows x cols, the flat view of every rank).
            # Was the product of `shape`, which a field of rank 0 .. 2 leaves EMPTY (core/result_array.mojo
            # `result_shaped`): every vector or matrix answer was widened as ONE element and its other words read past
            # an 8-byte buffer (the first verify run, local-units-r9: identity.fn-ndimage-zoom-float64 out[1] 0.0,
            # identity.fn-ndimage-affine-float64 out[1] 1e-323)
            var count = res.fields[k].count() * (2 if pairs else 1)
            var wide = List[UInt8](unsafe_uninit_length=max(count * 8, 8))
            var src_at = Int(res.fields[k].data.unsafe_ptr())
            var dst_at = Int(wide.unsafe_ptr())
            var tasks = max(1, min(count // 65536, 64))
            var chunk = (count + tasks - 1) // tasks

            def _widen(t: Int) {imm src_at, imm dst_at, imm count, imm chunk}:
                var s = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src_at)
                var d = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst_at)
                for i in range(t * chunk, min(t * chunk + chunk, count)):  # native data loop (one chunk's words)
                    d[unsafe_offset=i] = Float64(s[unsafe_offset=i])

            host_parallelize(_widen, tasks, 2 * count)
            res.fields[k].data = wide^
            res.fields[k].dtype = FN_C128 if pairs else FN_F64
            res.dtypes[which] = FN_C128 if pairs else FN_F64
            return


def fn_own_addresses(aa: Int, na: Int, slot: Int, fields_at: Int) -> List[Int]:
    """The entry's own copy of the call's `na` address words (borrowed at `aa`) with word `slot` = the address of
    the entry's FnResult (`fields_at`). Once per call (na words)."""
    var src = FnIntPtr(unsafe_from_address=aa)
    var own = List[Int](length=max(na, 1), fill=0)
    for k in range(na):  # small-loop(the request's address words, once per call)
        own[k] = src[unsafe_offset=k]
    own[slot] = fields_at
    return own^


@always_inline
def fn_shape_text(dims: List[Int]) -> String:
    """A shape as Python prints the tuple (core/tensor_view.mojo `shape_text`, the doors' own). Refusals only."""
    return shape_text(dims)


# ---- ONE FIELD AT A TIME (moved unchanged from core/entry_result_fields.mojo, lane audit-p3-f2b; lane W2-CORE: one
# set of entry helpers). Each builds ONE field: a scalar (rank 0), a vector (rank 1, cols 0) or a row-major matrix
# (rank 2) of the bytes the entry wrote; a TEXT field is decision (a)'s (rows NUL-ended values, cols 0, rank 1). Once
# per field per call; no loop over elements here but the TEXT bytes' copy. No state.


def field_bytes(count: Int, dtype: Int) -> List[UInt8]:
    """Zeroed bytes for `count` elements of `dtype` (at least one byte: an address the entry may hand out)."""
    return List[UInt8](length=max(count * result_item_bytes(dtype), 1), fill=UInt8(0))


def field_f64(name: String, value: Float64) -> ResultArray:
    """A float64 scalar field (rank 0)."""
    var data = field_bytes(1, MEMBER_F64)
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = value
    return ResultArray(name.copy(), MEMBER_F64, 0, 1, 0, data^)


def field_i64(name: String, value: Int) -> ResultArray:
    """An int64 scalar field (rank 0)."""
    var data = field_bytes(1, MEMBER_I64)
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = Int64(value)
    return ResultArray(name.copy(), MEMBER_I64, 0, 1, 0, data^)


def field_vector(name: String, dtype: Int, rows: Int, var data: List[UInt8]) -> ResultArray:
    """A vector field (rank 1) of `rows` elements the entry wrote into `data` (field_bytes(rows, dtype))."""
    return ResultArray(name.copy(), dtype, 1, rows, 0, data^)


def field_matrix(name: String, dtype: Int, rows: Int, cols: Int, var data: List[UInt8]) -> ResultArray:
    """A row-major matrix field (rank 2, rows x cols) the entry wrote into `data` (field_bytes(rows * cols, dtype)); a
    rows x 0 matrix holds no element (its `is_zero_width()`; lane core-owed-d: never read as a vector of `rows`)."""
    return ResultArray(name.copy(), dtype, 2, rows, cols, data^)


def field_text(name: String, values: List[String]) -> ResultArray:
    """A TEXT field (rank 1): the values NUL-ended back to back (none: zero values, one NUL-free empty buffer)."""
    var data = List[UInt8]()
    for i in range(len(values)):  # small-loop(the field's values: model-sized)
        var bytes = values[i].as_bytes()
        for k in range(len(bytes)):  # small-loop(one value's bytes)
            data.append(bytes[k])
        data.append(UInt8(0))
    return ResultArray(name.copy(), FN_TEXT, 1, len(values), 0, data^)


def fields_mint(var fields: List[ResultArray]) raises -> Int:
    """The RESULT handle of the fields (the call body answers it as the call's RESULT: audit-p3-f3b SN2)."""
    return result_mint(-1, fields^)
