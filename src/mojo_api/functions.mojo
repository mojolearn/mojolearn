# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MOJO ADAPTER'S FUNCTION CALL (lane A2-R, 2026-12-06; OVER THE C ENTRIES since lane mojo-over-c, 2026-12-09):
one call of a public function of the core through the exported C entries of the linked library (mojolearn_function_find
/ _describe / _output / _call, mojo_api/capi_extern.mojo: mojo_api/member.mojo module note), so a Mojo user gets the
same admission, refusal texts and outputs as every language, the core's process lock (taken behind the entry) and the
CPU column's forward of a GPU library (a host-only function, or one asked device='cpu', runs in the CPU library beside
it: the entry forwards it).

  id        `function_id(path)`: mojolearn_function_find, ONCE per path (keep the id; a call looks nothing up by name).
            Its visible outputs' names and kinds are read ONCE per id per process (mojolearn_function_describe /
            _output) and kept (`_FUNCTION_META`)
  call      `function_call(id, keys, values, array_keys, arrays)`: named values (mojo_api/member.mojo named_*, laid
            out by mojo_api/capi_pack.mojo `CNamed`), arrays by key (`FunctionArray`: the caller's elements, row-major,
            by address; the list borrowed read-only, an array the function would write refused: audit w682d), or
            `function_call_in_place(...)` for a call that gives such an array (the list borrowed `mut`, lane w682c: an
            array it writes is written into its own elements, read back from the same list); one body, the visible
            scalars into one buffer and every array output
            kept in the call's RESULT, read back once each as float64 (one conversion by the core:
            mojolearn_result_get) and the RESULT freed before the call returns
  outputs   `FunctionOutputs`: each visible output by name, row-major float64 elements and its shape; an output absent
            for these values (`present` False) holds nothing; a complex output as its (re, im) parts, an entry-minted
            output read from the RESULT, and the call's warnings (`notices`, `notice_categories`)

THREADS: the core takes the process-wide lock itself for a function call (core/function_route.mojo `function_run`), so
a caller may call from any thread and serializes nothing. Serial by nature (one call); the function's body is parallel
inside as its family is.
"""
from std.memory import ArcPointer
from std.ffi import _Global
# lane mojo-link-c: the header's words and the library's entries (mojo_api/capi_extern.mojo, generated from the
# headers: THE ONE dtype table's codes, capi/mojolearn_core.h MOJOLEARN_DTYPE_*) and the adapter's own values
# (mojo_api/values.mojo); were core/member_abi.mojo, core/member_schema_types.mojo, core/shared_slot.mojo and the C
# root itself, called in process
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_C64, MEMBER_C128, MEMBER_U8, MEMBER_I8, MEMBER_U32,
    MEMBER_BF16, MEMBER_F16, MEMBER_BOOL, MEMBER_ESTIMATOR, MEMBER_DATETIME_NS, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NONE,
    CAPI_DTYPE_TEXT, MEMBER_LAYOUT_SPARSE,
    mojolearn_function_find, mojolearn_function_describe, mojolearn_function_output, mojolearn_function_call,
    mojolearn_function_array,
    mojolearn_member_free,
)
# audit w682d: describe's bit of a function that writes an array it is given (the header's word; capi_extern's EXTERN_WORDS)
from mojo_api.capi_extern import CAPI_FUNCTION_WRITES_IN_PLACE
# lane w691 (ABI 17): a host array lent as a CPU DLPack tensor (`dlpack_lend`) and a DLPack tensor as a function's array
# in the direct form (`FunctionArray.dlpack`)
from mojo_api.capi_extern import (
    mojolearn_dlpack_lend, ADMIT_STRIDED_WORDS, CAPI_LAYOUT_DLPACK, CAPI_DLPACK_VERSIONED, CAPI_DLPACK_READ_ONLY,
)
from mojo_api.functions_generated import number_arrays
from mojo_api.values import SchemaValue, slot_lock, slot_unlock, slot_word, DLPackTensor, dtype_bytes
from mojo_api.capi_pack import (
    c_named, c_text, text_of, capi_check, CArrays, result_has, result_size, result_f64, result_i64, result_text_bytes,
    result_names, notices_into, result_free, TextBuffer, result_key_name,
)
from mojo_api.member import mojo_api_error, PackedTexts, text_labels, text_values, named_text, TEXT_WORD
# lane w632: a state a function answered, owned as the Member a generated class wraps (AnsweredState.member)
from mojo_api.member import Member
from mojo_api.member import SparseInput  # lane w791: a sparse matrix as a function's array
# the one nested-RESULT reading and the one tree packer
from mojo_api.member import result_nested_count, result_field_f64, TreeValue
# lane fields-form: a RESULT's one read and its readers
from mojo_api.capi_pack import ResultDir, dir_has, dir_size, dir_f64, dir_i64, dir_bytes, dir_text_bytes

#: capi/mojolearn_core.h MOJOLEARN_SPARSE_CSR
comptime _SPARSE_CSR = 1
#: capi/mojolearn_core.h MOJOLEARN_OUTPUT_KIND_SCALAR (a visible output answered in `values`)
comptime _OUTPUT_SCALAR = 0


struct FunctionArray(Copyable, Movable):
    """One array argument: `rows` x `cols` (cols 0: a vector of `rows` elements) of `dtype` (MEMBER_F32 / _F64 / _I32 /
    _I64, ...), row-major, held in the one list of its dtype. The caller's List is MOVED in (`FunctionArray.f64(xs^,
    ...)`): no copy of the elements (an adapter adds no copy of the data per call); a caller that keeps its list passes
    `xs.copy()`, its own choice. The entry reads the list this value owns, by address, for the call."""

    var f32s: List[Float32]
    var f64s: List[Float64]
    var i32s: List[Int32]
    var i64s: List[Int64]
    # TEXT labels (a metric's y_true / y_pred on str labels), packed once (`text_labels`: the values' UTF-8 bytes, each
    # NUL-ended, after the words that describe them), a vector of `rows` values
    var texts: PackedTexts
    # uint8 / int8 / uint32 / bfloat16-bits elements (complex64 travels in `f32s`, complex128 in `f64s`, as their (re,
    # im) parts)
    var u8s: List[UInt8]
    var i8s: List[Int8]
    var u32s: List[UInt32]
    var bf16s: List[UInt16]
    var rows: Int
    var cols: Int
    var dtype: Int
    # a rank above 2 (`with_shape`): its int64 extents (empty: the rows / cols form, rank 1 or 2, or rank 0 below)
    var shape: List[Int64]
    # rank 0 (`with_shape` of no extents: one element, Python's float as an array); was sent as a (1,) vector, so a
    # function answered (1, n) where Python answers (n,) (astro.euler_to_quaternion's angle, kepler_to_state)
    var rank0: Bool
    # lane w691 (ABI 17): a DLPack tensor given AS ITSELF (`FunctionArray.dlpack`): its managed tensor's address (0 for
    # every other array), the dtype word MOJOLEARN_LAYOUT_DLPACK (| VERSIONED), rank 0: the core reads the tensor
    var managed: Int

    def __init__(out self, rows: Int, cols: Int, dtype: Int):
        self.f32s = List[Float32]()
        self.f64s = List[Float64]()
        self.i32s = List[Int32]()
        self.i64s = List[Int64]()
        self.texts = PackedTexts()
        self.u8s = List[UInt8]()
        self.i8s = List[Int8]()
        self.u32s = List[UInt32]()
        self.bf16s = List[UInt16]()
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.shape = List[Int64]()
        self.rank0 = False
        self.managed = 0

    @staticmethod
    def dlpack(tensor: DLPackTensor) -> FunctionArray:
        """Lane w691 (ABI 17): the tensor a DLPackTensor owns as a function's array, in the direct form (its address,
        MOJOLEARN_LAYOUT_DLPACK | its VERSIONED flag, rank 0): the core describes it at the call's entry and in the
        sizing call, refusing in its words what it cannot read. Borrowed: name the owner again after the call
        (`_ = owner.address()`), or Mojo may end it, and free the tensor, before the call reads it."""
        var a = FunctionArray(0, 0, CAPI_LAYOUT_DLPACK | tensor.flags)
        a.managed = tensor.managed
        a.rank0 = True  # (rank 0, no extents: the tensor states them)
        return a^

    @staticmethod
    def csr(rows: Int, cols: Int, var data: List[Float64], var indices: List[Int32],
            var indptr: List[Int64]) -> FunctionArray:
        """Lane w791: a sparse matrix as a function's array, its CSR parts (offsets and columns from 0) moved in:
        MOJOLEARN_LAYOUT_SPARSE, the descriptor laid out at the call (`_ArrayWords`). The core checks the parts against
        the shape and refuses a sparse array in words where it takes a dense one."""
        var a = FunctionArray(rows, cols, MEMBER_LAYOUT_SPARSE)
        a.f64s = data^
        a.i32s = indices^
        a.i64s = indptr^
        return a^

    @staticmethod
    def text(values: List[String], outputs: Int = 1) raises -> FunctionArray:
        """A TEXT array of labels (MOJOLEARN_DTYPE_TEXT, rank 1): the one packing copy of the values, the labels' form.
        `outputs` above 1: the labels of several outputs, `outputs` a row, row by row (rank 2)."""
        var several = outputs > 1
        var a = FunctionArray((len(values) // outputs) if several else len(values), outputs if several else 0, TEXT_WORD)
        a.texts = text_labels(values, outputs)
        return a^

    @staticmethod
    def _check(count: Int, rows: Int, cols: Int) raises:
        var want = rows * (cols if cols > 0 else 1)
        if rows < 0 or cols < 0 or count != want:
            raise mojo_api_error("an array of shape (" + String(rows) + ", " + String(cols) + ") holds "
                + String(want) + " elements, got " + String(count))

    @staticmethod
    def f64(var values: List[Float64], rows: Int, cols: Int) raises -> FunctionArray:
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_F64)
        a.f64s = values^
        return a^

    @staticmethod
    def f32(var values: List[Float32], rows: Int, cols: Int) raises -> FunctionArray:
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_F32)
        a.f32s = values^
        return a^

    @staticmethod
    def i32(var values: List[Int32], rows: Int, cols: Int) raises -> FunctionArray:
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_I32)
        a.i32s = values^
        return a^

    @staticmethod
    def i64(var values: List[Int64], rows: Int, cols: Int) raises -> FunctionArray:
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_I64)
        a.i64s = values^
        return a^

    @staticmethod
    def datetime_ns(var values: List[Int64], rows: Int, cols: Int) raises -> FunctionArray:
        """Datetimes as int64 nanoseconds since 1970-01-01 (MOJOLEARN_DTYPE_DATETIME_NS, 8 bytes each: resample's
        datetime array), moved in. An int64 array is never read as nanoseconds: only this form passes datetimes."""
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_DATETIME_NS)
        a.i64s = values^
        return a^

    @staticmethod
    def u8(var values: List[UInt8], rows: Int, cols: Int) raises -> FunctionArray:
        """uint8 elements (a mask, a fingerprint: MOJOLEARN_DTYPE_U8), moved in."""
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_U8)
        a.u8s = values^
        return a^

    @staticmethod
    def i8(var values: List[Int8], rows: Int, cols: Int) raises -> FunctionArray:
        """int8 codes (the low-bit tensors: MOJOLEARN_DTYPE_I8), moved in."""
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_I8)
        a.i8s = values^
        return a^

    @staticmethod
    def bools(var values: List[UInt8], rows: Int, cols: Int) raises -> FunctionArray:
        """bool elements, one byte each, 0 false (MOJOLEARN_DTYPE_BOOL: a fingerprint's bits, a mask), moved in. The
        caller's bytes are read as given (any nonzero byte is true)."""
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_BOOL)
        a.u8s = values^
        return a^

    @staticmethod
    def u32(var values: List[UInt32], rows: Int, cols: Int) raises -> FunctionArray:
        """uint32 elements (MOJOLEARN_DTYPE_U32), moved in."""
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_U32)
        a.u32s = values^
        return a^

    @staticmethod
    def bf16(var bits: List[UInt16], rows: Int, cols: Int) raises -> FunctionArray:
        """bfloat16 elements as their 16-bit words (MOJOLEARN_DTYPE_BF16, taken as given), moved in."""
        FunctionArray._check(len(bits), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_BF16)
        a.bf16s = bits^
        return a^

    @staticmethod
    def f16(var bits: List[UInt16], rows: Int, cols: Int) raises -> FunctionArray:
        """float16 elements as their IEEE half words (MOJOLEARN_DTYPE_F16, taken as given: a safetensors F16 tensor's
        bits), moved in. Held in the 16-bit word list, as bfloat16's."""
        FunctionArray._check(len(bits), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_F16)
        a.bf16s = bits^
        return a^

    @staticmethod
    def c64(var parts: List[Float32], rows: Int, cols: Int) raises -> FunctionArray:
        """complex64 elements as their interleaved (re, im) float32 parts (2 x rows x cols parts: MOJOLEARN_DTYPE_C64;
        rows / cols count ELEMENTS), moved in."""
        if len(parts) % 2 != 0:
            raise mojo_api_error("a complex64 array holds (re, im) pairs, got " + String(len(parts)) + " parts")
        FunctionArray._check(len(parts) // 2, rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_C64)
        a.f32s = parts^
        return a^

    @staticmethod
    def c128(var parts: List[Float64], rows: Int, cols: Int) raises -> FunctionArray:
        """complex128 elements as their interleaved (re, im) float64 parts (MOJOLEARN_DTYPE_C128), moved in."""
        if len(parts) % 2 != 0:
            raise mojo_api_error("a complex128 array holds (re, im) pairs, got " + String(len(parts)) + " parts")
        FunctionArray._check(len(parts) // 2, rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_C128)
        a.f64s = parts^
        return a^

    def with_shape(var self, extents: List[Int]) raises -> FunctionArray:
        """This array as rank len(extents) (3 .. 8; numpy.fft's `a`, a volume; or 0: its one element as a rank-0
        array, Python's float), its elements row-major: the extents' product must be the element count (the entry's
        ranks / shapes words)."""
        if len(extents) == 0:
            if self.rows * (self.cols if self.cols > 0 else 1) != 1:
                raise mojo_api_error("a rank-0 array holds one element, got "
                    + String(self.rows * (self.cols if self.cols > 0 else 1)))
            self.rank0 = True
            return self^
        if len(extents) < 3 or len(extents) > 8:
            raise mojo_api_error("with_shape takes 0 or 3 .. 8 extents (rank 1 and 2 are rows / cols), got "
                + String(len(extents)))
        var count = 1
        for axis in range(len(extents)):  # small-loop(the array's axes: at most 8)
            if extents[axis] < 0:
                raise mojo_api_error("an extent is >= 0, got " + String(extents[axis]))
            count *= extents[axis]
        var have = self.rows * (self.cols if self.cols > 0 else 1)
        if count != have:
            raise mojo_api_error("a shape of " + String(count) + " elements for an array of " + String(have))
        self.shape = List[Int64](capacity=len(extents))
        for axis in range(len(extents)):  # small-loop(the array's axes)
            self.shape.append(Int64(extents[axis]))
        return self^

    def address(self) -> Int:
        """The address of the elements (0 when there are none; the call then hands the core a non-NULL address, since
        NULL data is the C header's ABSENT array and an empty array is given: `_ArrayWords`)."""
        if self.managed != 0:
            return self.managed  # lane w691: a DLPack tensor in the direct form (one compare for every other array)
        if self.dtype == MEMBER_F64 or self.dtype == MEMBER_C128:
            return Int(self.f64s.unsafe_ptr()) if len(self.f64s) > 0 else 0
        if self.dtype == MEMBER_I32:
            return Int(self.i32s.unsafe_ptr()) if len(self.i32s) > 0 else 0
        if self.dtype == MEMBER_I64 or self.dtype == MEMBER_DATETIME_NS:  # (lane arrow-y: datetimes held in i64s)
            return Int(self.i64s.unsafe_ptr()) if len(self.i64s) > 0 else 0
        if self.dtype == TEXT_WORD:
            return self.texts.address()
        if self.dtype == MEMBER_U8 or self.dtype == MEMBER_BOOL:  # (a BOOL array's bytes are held in u8s)
            return Int(self.u8s.unsafe_ptr()) if len(self.u8s) > 0 else 0
        if self.dtype == MEMBER_I8:
            return Int(self.i8s.unsafe_ptr()) if len(self.i8s) > 0 else 0
        if self.dtype == MEMBER_U32:
            return Int(self.u32s.unsafe_ptr()) if len(self.u32s) > 0 else 0
        if self.dtype == MEMBER_BF16 or self.dtype == MEMBER_F16:  # (both held as 16-bit words in bf16s)
            return Int(self.bf16s.unsafe_ptr()) if len(self.bf16s) > 0 else 0
        return Int(self.f32s.unsafe_ptr()) if len(self.f32s) > 0 else 0

    # (Deleted, lane mojo-over-c: `view`, the core's FunctionView of this array. The entry reads the array by its
    # address, rank, extents and dtype word: `_ArrayWords` below.)


def dlpack_lend(a: FunctionArray, versioned: Bool = False) raises -> DLPackTensor:
    """Lane w691 (ABI 17; capi/mojolearn_core.h "DLPACK AND THE ARROW C DATA INTERFACE", OUT): a CPU DLPack tensor
    (kDLCPU, C order) over `a`'s own elements, made by the CORE (mojolearn_dlpack_lend: no copy, the tensor's layout
    written by the core), owned by the answer: its drop calls the tensor's deleter EXACTLY ONCE (mojolearn_dlpack_free),
    which ends the core's export. `a` stays alive and unmoved while the tensor lives (no release callback: Mojo hands
    the core no function pointer here). A TEXT, date-time or 4-byte logical array is refused in the core's words. For
    tests and interchange: give it where an array goes with `FunctionArray.dlpack` (or `DLPackTensor.view`). `a` is
    borrowed, not mutable, so the tensor is lent READ-ONLY (lane w701a): the core refuses it where a call writes it."""
    if a.managed != 0:
        # lane w691a: a FunctionArray that IS a DLPack tensor (`FunctionArray.dlpack`) has no host elements of its own
        # here: its address is the managed tensor's, which this would have described as element data
        raise Error("ValueError: dlpack_lend takes a host array; this one is a DLPack tensor already (give it as itself)")
    var desc = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    var code = a.dtype & 255
    var item = dtype_bytes(code)
    var extents = List[Int64]()
    if a.rank0:
        pass
    elif len(a.shape) > 0:
        extents = a.shape.copy()
    elif a.cols == 0:
        extents.append(Int64(a.rows))
    else:
        extents.append(Int64(a.rows))
        extents.append(Int64(a.cols))
    desc[0] = Int64(a.address())
    desc[1] = Int64(code)
    desc[2] = Int64(len(extents))
    var step = item
    var axis = len(extents) - 1
    while axis >= 0:  # small-loop(the array's axes: at most 8, last first)
        desc[6 + axis] = extents[axis]
        desc[14 + axis] = Int64(step)  # C order, in bytes
        step *= max(Int(extents[axis]), 1)
        axis -= 1
    var managed = List[Int64](length=1, fill=Int64(0))
    var flags = CAPI_DLPACK_READ_ONLY | (CAPI_DLPACK_VERSIONED if versioned else 0)
    capi_check(mojolearn_dlpack_lend(Int(desc.unsafe_ptr()), flags, 0, 0, Int(managed.unsafe_ptr())))
    _ = len(desc)  # (read through its address by the call: AGENTS.md part 6)
    var address = Int(managed[0])
    _ = len(managed)
    return DLPackTensor(address, versioned)


struct FunctionOutputs(Movable):
    """The visible outputs of one call, in the function's order: `names[k]`, `present[k]` (False: absent for these
    values), `values[k]` its elements row-major as float64 (a scalar: one), `rows[k]` x `cols[k]` (cols 0: a vector;
    a rank above 2 is its row-major flat view). A mapping output's fields follow under their dotted names, one key per
    '.'-separated part: a '.' or '%' inside a key is written "%2E" / "%25" (the key "a.b" of npde_tests is the name
    "npde_tests.a%2Eb"), so splitting a name at '.' gives its keys exactly."""

    var names: List[String]
    var present: List[Bool]
    var values: List[List[Float64]]
    var rows: List[Int]
    var cols: List[Int]
    # a TEXT output's values (get_feature_names_out's names; empty for every other output, whose `values` hold its
    # numbers)
    var texts: List[List[String]]
    # the warnings the call left on its RESULT, in Python's order, and their categories (MOJOLEARN_NOTICE_CATEGORY_*,
    # named by mojo_api/member.mojo `notice_category_name`): the C API's mojolearn_result_notice
    var notices: List[String]
    var notice_categories: List[Int]
    # an int64 output's words exact (a state handle of 2**53 and above is not a float64), empty for any other output:
    # the handles `take_state` / `take_handle` adopt and `handle` reads
    var exact: List[List[Int64]]
    # a nested output's items (the core's "<output>.<i>" fields, a LIST in "@nesting"), one float64 List each; empty for
    # every other output (aligned with the names)
    var lists: List[List[List[Float64]]]
    # the extents of the array outputs of rank above 2, one after the other: [output, rank, extents ...] (empty when
    # every output is a scalar, a vector or a matrix); `shape` reads them
    var high: List[Int]

    def shape(self, k: Int) -> List[Int]:
        """Output k's extents, axis 0 first, a rank above 2 included."""
        var at = 0
        while at < len(self.high):  # small-loop(the outputs of rank above 2)
            var rank = self.high[at + 1]
            if self.high[at] == k:
                var extents = List[Int](capacity=rank)
                for a in range(rank):  # small-loop(the output's axes: at most 8)
                    extents.append(self.high[at + 2 + a])
                return extents^
            at += 2 + rank
        var flat: List[Int] = [self.rows[k]]
        if self.cols[k] > 0:
            flat.append(self.cols[k])
        return flat^

    def __init__(out self):
        self.high = List[Int]()
        self.names = List[String]()
        self.present = List[Bool]()
        self.values = List[List[Float64]]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.texts = List[List[String]]()
        self.notices = List[String]()
        self.notice_categories = List[Int]()
        self.exact = List[List[Int64]]()
        self.lists = List[List[List[Float64]]]()

    def text(self, name: String) raises -> List[String]:
        """TEXT output `name`'s values; refused in words when the function has no such output or it is absent."""
        var k = self.index(name)
        if k < 0 or not self.present[k]:
            raise mojo_api_error("no output named '" + name + "' in this call's outputs")
        return self.texts[k].copy()

    def index(self, name: String) -> Int:
        """The position of output `name`, -1 when the function has none (a scan of its few outputs, once per read)."""
        for k in range(len(self.names)):  # small-loop(the function's visible outputs)
            if self.names[k] == name:
                return k
        return -1

    def get(self, name: String) raises -> List[Float64]:
        """Output `name`'s elements (row-major float64); refused in words when the function has no such output or it
        is absent for the call's values."""
        var k = self.index(name)
        if k < 0 or not self.present[k]:
            raise mojo_api_error("no output named '" + name + "' in this call's outputs")
        if len(self.values[k]) == 0 and k < len(self.exact) and len(self.exact[k]) > 0:
            raise mojo_api_error("output '" + name + "' holds datetime64[ns] values: read them with words('" + name
                + "')")
        return self.values[k].copy()

    def words(self, name: String) raises -> List[Int64]:
        """Output `name`'s int64 words, exact: a datetime64[ns] output's nanoseconds since 1970-01-01, an int64 or
        state-handle output's words; refused in words when the call has no such output or it holds no int64 words."""
        var k = self.index(name)
        if k < 0 or not self.present[k] or k >= len(self.exact) or len(self.exact[k]) == 0:
            raise mojo_api_error("no int64 or datetime64[ns] output named '" + name + "' in this call's outputs")
        return self.exact[k].copy()

    def ints(self, name: String) raises -> List[Int]:
        """Output `name`'s elements as Python's ints (a change of type: the core's float64 holds each exactly)."""
        var k = self.index(name)
        if k < 0 or not self.present[k]:
            raise mojo_api_error("no output named '" + name + "' in this call's outputs")
        ref values = self.values[k]
        var out = List[Int](capacity=len(values))
        for i in range(len(values)):  # small-loop(the output's elements, once per read)
            out.append(Int(values[i]))
        return out^

    def sparse(self, name: String) raises -> FunctionArray:
        """Lane w791: sparse output `name` (its CSR parts "<name>.data", ".indices", ".indptr", ".shape":
        sparse.linalg.splu's L and U) as the array another function takes, so it goes back in as it came."""
        var extents = self.ints(name + ".shape")
        if len(extents) != 2:
            raise mojo_api_error("output '" + name + "' is not a sparse matrix")
        var columns = self.ints(name + ".indices")
        var offsets = self.ints(name + ".indptr")
        var indices = List[Int32](capacity=len(columns))
        for i in range(len(columns)):  # small-loop(the output's elements, once per read)
            indices.append(Int32(columns[i]))
        var indptr = List[Int64](capacity=len(offsets))
        for i in range(len(offsets)):  # small-loop(the output's rows, once per read)
            indptr.append(Int64(offsets[i]))
        return FunctionArray.csr(extents[0], extents[1], self.get(name + ".data"), indices^, indptr^)

    def flag(self, name: String) raises -> Bool:
        """A scalar flag output (has_bf16's `available`, is_packed's `packed`: the core answers it as
        MOJOLEARN_DTYPE_BOOL, its value word 0 / 1) as Python's bool."""
        var values = self.get(name)
        return len(values) > 0 and values[0] != 0.0

    def handle(self, name: String) raises -> Int:
        """A scalar state-handle output's handle, exact (0: None). Compare it with the handle of the estimator you gave
        (the generated FN_<PATH>_<OUTPUT>_GIVEN_PARAM names that param): the same handle is your own object, never
        taken."""
        var k = self.index(name)
        if k < 0 or not self.present[k] or k >= len(self.exact) or len(self.exact[k]) == 0:
            raise mojo_api_error("no state-handle output named '" + name + "' in this call's outputs")
        return Int(self.exact[k][0])

    def take_handle(mut self, name: String, family: Int) raises -> AnsweredState:
        """The NEW state a scalar output answers (the manifest's "handle_family": check_cv's splitter, get_scorer's
        specification), of member family `family`, owned by the AnsweredState (freed once); taken once (the output then
        holds 0)."""
        var h = self.handle(name)
        self.exact[self.index(name)][0] = 0
        return AnsweredState(family, h)

    def state_count(self, name: String) raises -> Int:
        """The number of states an output of NEW states holds (the manifest's "state_family": cross_validate's
        estimator): its (family, handle) rows."""
        var k = self.index(name)
        if k < 0 or not self.present[k] or k >= len(self.exact):
            raise mojo_api_error("no state output named '" + name + "' in this call's outputs")
        return len(self.exact[k]) // 2

    def take_state(mut self, name: String, item: Int) raises -> AnsweredState:
        """Item `item` of an output of NEW states, which the core answers as int64 rows (family, handle), owned by the
        AnsweredState (handle 0, a failed fit: an empty one); taken once (the item's handle then holds 0)."""
        var k = self.index(name)
        if k < 0 or k >= len(self.exact) or item < 0 or 2 * item + 1 >= len(self.exact[k]):
            raise mojo_api_error("no state item " + String(item) + " of output '" + name + "' in this call's outputs")
        var family = Int(self.exact[k][2 * item])
        var h = Int(self.exact[k][2 * item + 1])
        self.exact[k][2 * item + 1] = 0
        return AnsweredState(family, h)

    def list(self, name: String) raises -> List[List[Float64]]:
        """Output `name` as the list the core answers it as (a "split_by" output the core cut by its sizes, a "list" /
        "per_item" output): one float64 row-major List per item, read from the RESULT's "<name>.<i>" fields by the
        nesting the core wrote. No cut here."""
        var k = self.index(name)
        if k < 0 or not self.present[k]:
            raise mojo_api_error("no output named '" + name + "' in this call's outputs")
        return self.lists[k].copy()


struct AnsweredState(Movable):
    """A NEW state a function answered (cross_validate's fitted estimators, check_cv's splitter), owned by this value
    and freed exactly once when it goes (mojolearn_member_free). `value()` passes it on as an ESTIMATOR value; handle 0
    (a failed fit, None) holds nothing."""

    var family: Int
    var handle: Int

    def __init__(out self, family: Int, handle: Int):
        self.family = family
        self.handle = handle

    def __deinit__(deinit self):
        if self.handle != 0:
            _ = mojolearn_member_free(self.family, self.handle)  # a destructor cannot raise

    def value(self) raises -> SchemaValue:
        """This state as an ESTIMATOR value of a later call (its table handle, which the entry resolves)."""
        if self.handle == 0:
            raise mojo_api_error("this answered state is None (no state was made)")
        var handles: List[Int64] = [Int64(self.handle)]
        return SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())

    def member(mut self) raises -> Member:
        """This state as a Member owning it from here, the value a generated class wraps:
        `var s = outputs.take_state("adata", 0)`, then `SingleCellData(wrapped=s.member())` of read_h5ad's adata
        (`ImportedProgram` of import_model's program); its methods are then the class's. Taken once: this value then
        holds nothing (its handle 0), so the state is freed exactly once, by the Member. Its class is read once
        (mojolearn_estimator_class)."""
        # (lane w632, a parity defect: a function's state came back as an AnsweredState, which could only be passed on
        # as a value; no method of its class could be called on it. One Member per state taken, outside every loop.)
        if self.handle == 0:
            raise mojo_api_error("this answered state is None (no state was made)")
        var handle = self.handle
        self.handle = 0
        return Member(family=self.family, minted=handle)


struct DigestOf(Movable):
    """digest(value) of ANY value as ONE TREE (the adapter's one tree packer, mojo_api/member.mojo `TreeValue`, written
    node by node in Python's walk order) and the arrays inside it, moved in as the call's "items" list (an ARRAY node's
    word is its item index; a bool array's bytes with the BOOL dtype). The core writes the structure text from the
    TREE."""

    var tree: TreeValue
    var items: List[FunctionArray]

    def __init__(out self):
        self.tree = TreeValue()
        self.items = List[FunctionArray]()

    def array(mut self, var a: FunctionArray):
        """An array inside the value (a bool one holds its uint8 0 / 1 bytes; moved in: no copy of its elements)."""
        self.tree.array(len(self.items))
        self.items.append(a^)


def digest(var value: DigestOf) raises -> FunctionOutputs:
    """digest(value) of the value `value` holds: its TREE under the `structure` param and its arrays as `items` (the one
    function call)."""
    var keys: List[String] = ["structure"]
    var values = List[SchemaValue]()
    values.append(value.tree.value())
    var array_keys = List[String](length=len(value.items), fill=String("items"))
    var items = List[FunctionArray]()
    swap(items, value.items)
    return function_call(function_id("digest"), keys, values, array_keys, items)


def digest(var a: FunctionArray) raises -> FunctionOutputs:
    """digest(value) of one float32 / float64 / int32 / int64 array (Python's own array path: the array as `value`)."""
    var arrays = List[FunctionArray]()
    arrays.append(a^)
    var array_keys: List[String] = ["value"]
    return function_call(function_id("digest"), List[String](), List[SchemaValue](), array_keys, arrays)


def function_id(path: String) raises -> Int:
    """The id of the public function at `path` ("metrics.r2_score"; a top-level one its bare name), refused in the
    core's words when the library has none (mojolearn_function_find): resolve it ONCE and keep it."""
    var name = c_text(path)
    var out = Array[Int64, 1](fill=Int64(0))
    capi_check(mojolearn_function_find(Int(name.unsafe_ptr()), Int(out.unsafe_ptr())))
    _ = len(name)
    var numbers = number_arrays(path)
    if len(numbers) > 0:
        _keep_numbers(Int(out[0]), numbers^)
    return Int(out[0])


# ---- a function's visible outputs, read ONCE per id per process (mojolearn_function_describe / _output)


struct _OutputsMeta(Movable):
    """One function's visible outputs: `names[k]`, `kinds[k]` (MOJOLEARN_OUTPUT_KIND_*), read once per id per process
    and shared, never copied (lane mojo-audit: a call took a copy of both lists, a heap block a name, every call)."""

    var names: List[String]
    var kinds: List[Int]
    # audit w682d, lane w854: the arrays the function writes when they are given (mojolearn_function_array's *dtypes
    # carries MOJOLEARN_FUNCTION_WRITES_IN_PLACE; empty for most functions): only `function_call_in_place` takes one
    var written: List[String]
    # the arrays that may be given as one named number (functions_generated.mojo `number_arrays`; empty for most functions)
    var numbers: List[String]

    def __init__(out self, var names: List[String], var kinds: List[Int], var written: List[String],
                 var numbers: List[String]):
        self.names = names^
        self.kinds = kinds^
        self.written = written^
        self.numbers = numbers^


struct _FunctionMeta(Defaultable, Movable):
    """The visible outputs of each function id asked so far (`ids[k]`, `metas[k]`), and the lock word; filled once per
    id, read by every later call of it (an ArcPointer handed out: one count increment, no copy)."""

    var lock: List[Int64]
    var ids: List[Int]
    var metas: List[ArcPointer[_OutputsMeta]]
    # the functions found that have an array which may be one named number (`numbered[k]`), and its names
    var numbered: List[Int]
    var numbers: List[List[String]]

    def __init__(out self):
        # side-effect free besides building the value (a std `_Global`'s first creation may run it twice)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.ids = List[Int]()
        self.metas = List[ArcPointer[_OutputsMeta]]()
        self.numbered = List[Int]()
        self.numbers = List[List[String]]()


# lane mojo-link-c: a std `_Global` of this adapter (was core/shared_slot.mojo's SharedSlot; V3: the value is no longer
# behind the SharedSlot layout word, so a process holding the old V2 slot never reads it as this one; V4, lane w854:
# the kept value names the written arrays; V5: and the arrays that may be one named number)
comptime _FUNCTION_META = _Global[
    StorageType=_FunctionMeta, name="MojolearnMojoApiFunctionMetaV5", init_fn=_FunctionMeta.__init__
]


def _keep_numbers(id: Int, var numbers: List[String]) raises:
    """Function `id`'s arrays that may be one named number, kept when the function is found (`function_id`): its first call
    puts them into its kept description (`_function_meta`)."""
    var slot = _FUNCTION_META.get_or_create_ptr()
    var word = slot_word(slot[].lock)
    slot_lock(word)
    var known = False
    for k in range(len(slot[].numbered)):  # small-loop(such functions found by this process: a few)
        if slot[].numbered[k] == id:
            known = True
            break
    if not known:
        slot[].numbered.append(id)
        slot[].numbers.append(numbers^)
    slot_unlock(word)


def _kept_numbers(id: Int) raises -> List[String]:
    """What `_keep_numbers` kept for function `id` (none: an empty list). Read once per id per process."""
    var slot = _FUNCTION_META.get_or_create_ptr()
    var word = slot_word(slot[].lock)
    var found = List[String]()
    slot_lock(word)
    for k in range(len(slot[].numbered)):  # small-loop(as above)
        if slot[].numbered[k] == id:
            found = slot[].numbers[k].copy()
            break
    slot_unlock(word)
    return found^


#: the bytes of an array's name, its NUL included (an entry given a shorter buffer refuses)
comptime _ARRAY_NAME_CAP = 1024


def _read_meta(id: Int, mut names: List[String], mut kinds: List[Int], mut written: List[String]) raises:
    """Function `id`'s visible outputs from the entries: the count (mojolearn_function_describe), then each output's
    name and kind (mojolearn_function_output: the text buffer protocol); and, for a function that writes an array it is
    given (audit w682d: describe's MOJOLEARN_FUNCTION_WRITES_IN_PLACE), the names of those arrays (lane w854:
    mojolearn_function_array, asked of no other function)."""
    var counts = Array[Int64, 4](fill=Int64(0))  # n_params, n_arrays, n_outputs, flags
    var at = Int(counts.unsafe_ptr())
    capi_check(mojolearn_function_describe(id, at, at + 8, at + 16, 0, 0, at + 24))
    var writes = (Int(counts[3]) & CAPI_FUNCTION_WRITES_IN_PLACE) != 0
    var n = Int(counts[2])
    for k in range(n):  # small-loop(the function's visible outputs, once per id per process)
        var kind = Array[Int64, 1](fill=Int64(0))
        var t = TextBuffer()
        capi_check(mojolearn_function_output(id, k, 0, 0, t.length_at(), Int(kind.unsafe_ptr()), 0, 0))
        t.size()
        capi_check(mojolearn_function_output(id, k, t.at(), t.cap(), 0, 0, 0, 0))
        names.append(t.text())
        kinds.append(Int(kind[0]))
    if not writes:
        return
    for k in range(Int(counts[1])):  # small-loop(the function's arrays, once per id per process)
        var dtypes = Array[Int64, 1](fill=Int64(0))
        var bytes = List[UInt8](length=_ARRAY_NAME_CAP, fill=0)
        capi_check(mojolearn_function_array(id, k, Int(bytes.unsafe_ptr()), _ARRAY_NAME_CAP,
                                            Int(dtypes.unsafe_ptr()), 0, 0))
        if (Int(dtypes[0]) & CAPI_FUNCTION_WRITES_IN_PLACE) != 0:
            var n_bytes = 0
            while n_bytes < _ARRAY_NAME_CAP and bytes[n_bytes] != 0:  # small-loop(one name's bytes)
                n_bytes += 1
            written.append(text_of(bytes, n_bytes))
        _ = len(bytes)  # (written by the entry through its address, AGENTS.md part 6)


def _refuse_written(written: List[String], array_keys: List[String]) raises:
    """`function_call`'s refusal of an array the core would write through its read-only borrow, given by its name or, in
    a list of named arrays, "<name>.<item>". Run only for a function that can write one."""
    for i in range(len(array_keys)):  # small-loop(the call's arrays)
        for k in range(len(written)):  # small-loop(the arrays the function writes: one)
            if array_keys[i] == written[k] or array_keys[i].startswith(written[k] + "."):
                raise Error("TypeError: mojolearn: this function writes the array '" + written[k] + "' it is given in "
                    + "place: call function_call_in_place, which borrows the arrays mut (function_call borrows them "
                    + "read-only)")


def _function_meta(id: Int) raises -> ArcPointer[_OutputsMeta]:
    """Function `id`'s visible outputs (names, kinds), read from the entries the first time the id is called in this
    process and kept (`_FUNCTION_META`): every later call pays one slot fetch, the slot's lock, a scan of the ids asked
    so far (a few) and one count increment. (Was the core's plan read in place: core/function_route.mojo
    `function_plan_at`.)"""
    var slot = _FUNCTION_META.get_or_create_ptr()
    var word = slot_word(slot[].lock)
    var known = _meta_kept(slot[], word, id, None)
    if known:
        return known.take()  # (moved out: no second count increment)
    var read_names = List[String]()
    var read_kinds = List[Int]()
    # (outside the lock: the entries take their own; a second reader repeats it)
    var read_written = List[String]()
    _read_meta(id, read_names, read_kinds, read_written)
    var made = ArcPointer[_OutputsMeta](_OutputsMeta(read_names^, read_kinds^, read_written^, _kept_numbers(id)))
    var kept = _meta_kept(slot[], word, id, made^)
    return kept.take()


def _meta_kept(mut meta: _FunctionMeta, word: MutPointer[Int64, MutUntrackedOrigin], id: Int,
               var made: Optional[ArcPointer[_OutputsMeta]]) -> Optional[ArcPointer[_OutputsMeta]]:
    """Under the slot's lock: id's kept outputs; when none is kept and `made` is given, `made` kept and answered (the
    first keep wins). The one scan of the ids asked so far (cxa-mojo-link: was written twice in `_function_meta`)."""
    slot_lock(word)
    for k in range(len(meta.ids)):  # small-loop(the function ids this process called: a few)
        if meta.ids[k] == id:
            var known = meta.metas[k].copy()
            slot_unlock(word)
            return known^
    if made:
        meta.ids.append(id)
        meta.metas.append(made.value().copy())
    slot_unlock(word)
    return made^


struct _ArrayWords(Movable):
    """The call's arrays as the entry reads them (capi/mojolearn_core.h "THE FUNCTIONS": key, data, rank, shape, dtype), laid
    out by the one packer (capi_pack `CArrays`): addresses into the caller's FunctionArrays (no copy). Only the
    addresses are read here; the borrow that lets the core write through them is the caller's (audit w682d:
    `function_call_in_place` holds the list `mut`, `function_call` immutably for a function that writes none)."""

    var block: CArrays
    # lane w791: the descriptors of the call's sparse arrays, each held with its array's parts (none: no words)
    var sparse: List[SparseInput]

    def __init__(out self, arrays: List[FunctionArray], array_keys: List[String]):
        self.sparse = List[SparseInput]()
        var n = len(arrays)
        self.block = CArrays(places=n, array_keys=array_keys)
        for i in range(n):  # small-loop(the call's arrays)
            self._put(i, arrays[i])

    def __init__(out self, arrays: List[FunctionArray], numbers: List[FunctionArray], array_keys: List[String]):
        """The same of the caller's arrays, then of the named numbers that go among them (`_NumbersMoved`)."""
        self.sparse = List[SparseInput]()
        var n = len(arrays)
        self.block = CArrays(places=n + len(numbers), array_keys=array_keys)
        for i in range(n):  # small-loop(the call's arrays)
            self._put(i, arrays[i])
        for i in range(len(numbers)):  # small-loop(the call's named numbers)
            self._put(n + i, numbers[i])

    def _put(mut self, i: Int, a: FunctionArray):
        """Array `a` as entry `i` of the block."""
        # an EMPTY given array (an extent 0: image.resize's (0, 4) image) never goes as NULL data, which the C header
        # reads as an absent optional array (the core refused "image must have 1 to 5 dimensions, got 0"): it goes
        # with this block's own extents address, which the core reads no element of. No allocation.
        var address = 0
        if a.dtype == MEMBER_LAYOUT_SPARSE:
            # (lane w791) the fifteen words over the array's own parts: a SparseInput's list never moves once made
            self.sparse.append(SparseInput.counted(
                _SPARSE_CSR, a.rows, a.cols, len(a.i32s), Int(a.f64s.unsafe_ptr()), MEMBER_F64,
                Int(a.i32s.unsafe_ptr()), MEMBER_I32, Int(a.i64s.unsafe_ptr()), MEMBER_I64, 0, len(a.i64s),
                len(a.i32s), len(a.f64s)))
            address = self.sparse[len(self.sparse) - 1].matrix().data
        else:
            address = a.address()
        var rank = 2
        if a.rank0:
            rank = 0  # (no extents read)
        elif len(a.shape) > 0:
            rank = len(a.shape)
            for axis in range(rank):  # small-loop(the array's axes: at most 8)
                self.block.put_extent(i, axis, a.shape[axis])
        else:
            self.block.put_extent(i, 0, Int64(a.rows))
            if a.cols == 0 and a.dtype != MEMBER_LAYOUT_SPARSE:
                rank = 1
            else:
                self.block.put_extent(i, 1, Int64(a.cols))
        self.block.put(i, address if address != 0 else self.block.extents_at(i), rank, a.dtype)


struct _NumbersMoved(Movable):
    """A call's named values and arrays with each named number of an array that may be one (`_OutputsMeta.numbers`: an orbit's
    mu, one number or one for each body) among the arrays, as an array of rank 0; None is an array not given. `array_keys`
    names the caller's arrays, then `numbers`."""

    var keys: List[String]
    var values: List[SchemaValue]
    var array_keys: List[String]
    var numbers: List[FunctionArray]

    def __init__(out self, named: List[String], keys: List[String], values: List[SchemaValue],
                 array_keys: List[String]) raises:
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.array_keys = array_keys.copy()
        self.numbers = List[FunctionArray]()
        for k in range(len(keys)):  # small-loop(the call's named values)
            var among = False
            for j in range(len(named)):  # small-loop(the function's such arrays)
                if named[j] == keys[k]:
                    among = True
                    break
            if among and values[k].kind == SCHEMA_VALUE_NONE:
                continue
            if among and values[k].kind == SCHEMA_VALUE_FLOAT:
                var one: List[Float64] = [values[k].number]
                self.numbers.append(FunctionArray.f64(one^, 1, 0).with_shape(List[Int]()))
                self.array_keys.append(keys[k].copy())
                continue
            if among and values[k].kind == SCHEMA_VALUE_INT:
                var whole: List[Int64] = [values[k].integer]
                self.numbers.append(FunctionArray.i64(whole^, 1, 0).with_shape(List[Int]()))
                self.array_keys.append(keys[k].copy())
                continue
            # (a text given for one stays a value: the core refuses it in its words)
            self.keys.append(keys[k].copy())
            self.values.append(values[k].copy())


def _push_field(mut out: FunctionOutputs, d: ResultDir, result: Int, name: String) raises:
    """One RESULT field appended to `out` under its KEY, decoded by the core (`result_key_name`: "t.%s7" is "t.7"; a
    '.' or '%' inside a key stays "%2E" / "%25", so "npde_tests.a%2Eb", the key "a.b", is never read as two levels),
    read by its field name (a TEXT field as its values, every other
    dtype as its float64 elements row-major, a complex one as its (re, im) parts). Lane fields-form: from the RESULT's
    one read `d` (no call where it lists the field and its bytes are read as stored)."""
    out.names.append(result_key_name(name))
    out.texts.append(List[String]())  # (aligned with the names; each filled by `_fill_field`)
    out.exact.append(List[Int64]())
    out.lists.append(List[List[Float64]]())
    _fill_field(out, d, result, name, False)


def _fill_field(mut out: FunctionOutputs, d: ResultDir, result: Int, name: String, words: Bool) raises:
    """THE ONE READ OF A PRESENT RESULT FIELD into `out`'s last output (its name, text, exact and list slots already
    appended): a TEXT field its NUL-ended values; a datetime64[ns] field its int64 nanoseconds exact, no float64 values
    (no float64 form; `FunctionOutputs.words`); else its float64 elements (a complex field as its (re, im) parts) and,
    with `words`, an int64 / state-handle field's words exact too. (wave2 w2-mojo fold: was two copies, `_push_field`'s
    and the visible outputs' in `function_call`; the DATETIME_NS float64 read the core refused, "not dtype 15",
    was resample's datetime column.)"""
    var size = dir_size(d, result, name)
    var last = len(out.names) - 1
    out.present.append(True)
    out.rows.append(size[0])
    if size[2] == CAPI_DTYPE_TEXT:
        out.texts[last] = text_values(dir_text_bytes(d, result, name))
        out.values.append(List[Float64]())
        out.cols.append(0)
        return
    if size[1] > 0:
        out.cols.append(size[1])
        var at = d.at(result, name)
        if at >= 0 and d.word(at, 2) > 2:
            out.high.append(last)
            out.high.append(d.word(at, 2))
            out.high.extend(d.shape(at))
    else:
        out.cols.append(0)
    if size[2] == MEMBER_DATETIME_NS:
        out.exact[last] = dir_i64(d, result, name)
        out.values.append(List[Float64]())
        return
    var elements = dir_f64(d, result, name)
    if words and (size[2] == MEMBER_I64 or size[2] == MEMBER_ESTIMATOR) and len(elements) > 0:
        # the int64 words exact, once ("state_family" / "handle_family" outputs)
        out.exact[last] = dir_i64(d, result, name)
    out.values.append(elements^)


def function_call(id: Int, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                  arrays: List[FunctionArray], every_field: Bool = False) raises -> FunctionOutputs:
    """ONE CALL of function `id` (mojolearn_function_call; module note), its arrays borrowed IMMUTABLY: the core reads
    them and writes none (audit w682d). A call that GIVES an array the function writes (the manifest's "inplace":
    mojolearn.nn.init's tensor, clip_grad_norm_'s gradients, an out= or output=) is refused here in words (lane w854:
    ndimage.zoom without its optional output= writes none and is answered; it was refused), before the core is reached:
    call `function_call_in_place`, which borrows the list `mut`. Refused in the core's words (the Python function's)
    as raised. The visible scalars come back in one buffer (an output absent for these values keeps its place as NaN
    there, and is ABSENT here, `present[k]` False, by the RESULT's "@present" byte, which the core keeps
    whenever an output is absent and a RESULT is asked: capi/mojolearn_core.h mojolearn_function_call; read as every
    other adapter reads it, never as a present NaN);
    every array output is kept in the RESULT and copied out once; the RESULT is freed before this returns.
    `every_field` (lane mojo-runner-fix): every public RESULT field no visible output names follows the visible
    outputs under its own name (a nested output's "<name>.<i>" items, lowbit.pack's "w"), the C runner's read of any
    field by name (mojolearn_result_get); only a caller that asks pays for those reads. (Deleted, lane w630a
    2026-12-23: `function_call_by_key` and its `by_key` output, genfix4 G4-1's one RESULT field per key, whose one
    output was read_h5ad's elements; read_h5ad answers a SingleCellData now, task L7.) The one length test of the kept
    description is all a call of a function that writes nothing pays for the refusal."""
    var meta = _function_meta(id)
    if len(meta[].written) > 0:
        _refuse_written(meta[].written, array_keys)
    if len(meta[].numbers) > 0:
        return _function_call_numbers(id, meta, keys, values, array_keys, arrays, every_field)
    var block = _ArrayWords(arrays, array_keys)
    var answer = _function_call_block(id, meta, keys, values, block, len(arrays), every_field)
    _ = len(arrays)  # (read by the call through their addresses, AGENTS.md part 6)
    return answer^


def _function_call_numbers(id: Int, meta: ArcPointer[_OutputsMeta], keys: List[String], values: List[SchemaValue],
                           array_keys: List[String], arrays: List[FunctionArray],
                           every_field: Bool) raises -> FunctionOutputs:
    """`function_call` of a function with an array that may be given as one named number (`_NumbersMoved`)."""
    var moved = _NumbersMoved(meta[].numbers, keys, values, array_keys)
    var block = _ArrayWords(arrays, moved.numbers, moved.array_keys)
    var answer = _function_call_block(id, meta, moved.keys, moved.values, block, len(moved.array_keys), every_field)
    _ = len(moved.numbers)  # (read by the call through their addresses, AGENTS.md part 6)
    _ = len(arrays)
    return answer^


def function_call_in_place(id: Int, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                           mut arrays: List[FunctionArray], every_field: Bool = False) raises -> FunctionOutputs:
    """ONE CALL of function `id` that writes some of its arrays in place (audit w682d; lane w682c made the one
    `function_call` borrow every list `mut`, so every read-only call needed a `var` list): `arrays` is borrowed
    MUTABLY, and an array the function writes (mojolearn.nn.init's tensor, clip_grad_norm_'s gradients, an out=) is
    written by the core into the FunctionArray's own elements, which the caller reads from the same list after the
    call (`arrays[k].f32s`), in its layout as given (the core writes back any other layout itself); a read-only array
    of the call is never written. Kept beside `function_call` because the borrow is the difference (a second input
    form, as Rust's ArrayMut beside ArrayRef): both run one body, `_function_call_block`. A function that writes
    nothing may be called here too."""
    var meta = _function_meta(id)
    var block = _ArrayWords(arrays, array_keys)
    var answer = _function_call_block(id, meta, keys, values, block, len(arrays), every_field)
    _ = len(arrays)  # (written by the call through their addresses, AGENTS.md part 6)
    return answer^


def _function_call_block(id: Int, meta: ArcPointer[_OutputsMeta], keys: List[String], values: List[SchemaValue],
                         block: _ArrayWords, n_arrays: Int,
                         every_field: Bool) raises -> FunctionOutputs:
    """The one body of `function_call` and `function_call_in_place` (module note): the call over the arrays' words
    `block` (the caller holds the list and its borrow), the outputs read back. Once per call."""
    ref names = meta[].names
    ref kinds = meta[].kinds
    var n_scalars = 0
    for k in range(len(kinds)):  # small-loop(the function's visible outputs)
        if kinds[k] == _OUTPUT_SCALAR:
            n_scalars += 1
    var scalars = List[Float64](length=max(n_scalars, 1), fill=0.0)
    var c = c_named(keys, values)
    var result = Array[Int64, 1](fill=Int64(0))
    capi_check(mojolearn_function_call(
        id, c.n, c.keys_at(), c.kinds_at(), c.numbers_at(), c.integers_at(), c.texts_at(), c.tuples_at(),
        c.handles_at(), n_arrays, block.block.keys_at(), block.block.ptrs_at(), block.block.ranks_at(),
        block.block.shapes_at(), block.block.dtypes_at(), 0, 0, 0, 0, 0, Int(scalars.unsafe_ptr()), n_scalars,
        Int(result.unsafe_ptr())))
    # (named again after the call: the entry read them through their addresses, AGENTS.md part 6; the arrays by the
    # two callers, which hold the list)
    _ = len(values)
    _ = c.n
    _ = block.block.n
    var handle = Int(result[0])
    var out = FunctionOutputs()
    var mapped = List[String]()  # the mapping outputs' "<name>." prefixes, read after the visible ones
    try:
        # (lane fields-form: the RESULT's ONE read, mojolearn_result_read, once per call that kept a RESULT: its public
        # names, every field's size and stored bytes, and its form fields ("@present", "@nesting"); each reader below
        # answers from it, by name only a field it does not list or the core must convert)
        var d = ResultDir.read(handle)
        var public = List[String]()
        var public_read = False
        var has_key = every_field  # (the trailing fields' read below)
        if handle != 0 and has_key:
            public = d.public_names()
            public_read = True
        # which visible outputs exist for these values: the "@present" form field (one byte per visible output) the
        # entry keeps when one is absent (FOR capi-root2 item 2); without it every output exists
        var present = List[Int64]()
        if handle != 0 and dir_has(d, handle, String("@present")):
            var flags = dir_bytes(d, handle, String("@present"))
            for i in range(len(flags)):  # small-loop(one byte per visible output)
                present.append(Int64(Int(flags[i])))
        var s = 0
        for k in range(len(names)):  # small-loop(the function's visible outputs)
            ref name = names[k]
            out.names.append(name.copy())
            out.texts.append(List[String]())
            out.exact.append(List[Int64]())  # (filled below for an int64 / state field)
            out.lists.append(List[List[Float64]]())  # (filled below for a nested output)
            if kinds[k] == _OUTPUT_SCALAR:
                var one: List[Float64] = [scalars[s] if s < len(scalars) else 0.0]
                s += 1
                out.present.append(k >= len(present) or present[k] != 0)
                out.values.append(one^)
                out.rows.append(1)
                out.cols.append(0)
                if handle != 0 and dir_has(d, handle, name):
                    # a scalar the manifest also keeps in the RESULT ("result": true: check_cv's splitter, a state
                    # handle of 2**53 and above that a float64 cannot hold): its int64 word exact, from the RESULT's one
                    # read (w31-pa, box run 0098, parity_a search row 12: take_handle found no exact word for 'cv');
                    # one directory lookup per scalar of a call that kept a RESULT
                    var size = dir_size(d, handle, name)
                    if size[2] == MEMBER_I64 or size[2] == MEMBER_ESTIMATOR:
                        out.exact[len(out.exact) - 1] = dir_i64(d, handle, name)
                continue
            var has = handle != 0 and dir_has(d, handle, name)
            # a field of the output's own name is read as its values even when "@nesting" lists it (a rank-1 LEAF
            # listed TUPLE / LIST: causal's band)
            var items = -1
            if handle != 0 and not has:
                items = result_nested_count(d, handle, name)
            if items >= 0:
                # an output the core cut by its sizes or listed by item ("<name>.<i>" fields, "<name>" a LIST in
                # "@nesting"): one float64 List per item (an item with no field is empty)
                var parts = List[List[Float64]](capacity=items)
                for j in range(items):  # driver-loop: over the output's items (one copy each)
                    parts.append(result_field_f64(d, handle, name + "." + String(j)))
                out.lists[len(out.lists) - 1] = parts^
                out.present.append(True)
                out.values.append(List[Float64]())
                out.rows.append(items)
                out.cols.append(0)
                continue
            if not has:
                # a MAPPING the core nests by name (fields "<name>.<field>": npde's npde_tests): present with no values
                # of its own, its fields following the visible outputs under their dotted names; else absent for these
                # values (no field of it in the RESULT)
                var prefix = name + "."
                var nested = False
                if not public_read and handle != 0:
                    public = d.public_names()
                    public_read = True
                for p in range(len(public)):  # small-loop(the RESULT's public fields)
                    if public[p].startswith(prefix):
                        nested = True
                        break
                out.present.append(nested)
                out.values.append(List[Float64]())
                out.rows.append(0)
                out.cols.append(0)
                if nested:
                    mapped.append(prefix^)
                continue
            _fill_field(out, d, handle, name, True)
        if has_key and handle != 0:
            # every public RESULT field no visible output names, by its key, in the RESULT's order
            var visible = len(out.names)
            for p in range(len(public)):  # small-loop(the RESULT's fields: one per key read)
                var named = False
                for q in range(visible):  # small-loop(the function's visible outputs)
                    if out.names[q] == public[p]:
                        named = True
                        break
                if not named:
                    _push_field(out, d, handle, public[p])
        if len(mapped) > 0 and not has_key:
            # a mapping output's fields, each under its dotted name, in the RESULT's order (with `has_key` the loop
            # above pushed them already: every field no visible output names; was pushed twice)
            for p in range(len(public)):  # small-loop(the RESULT's public fields)
                for q in range(len(mapped)):  # small-loop(the call's mapping outputs: one or two)
                    if public[p].startswith(mapped[q]):
                        _push_field(out, d, handle, public[p])
                        break
        if handle != 0:
            # the call's warnings (mojolearn_result_notice)
            notices_into(0, 0, handle, out.notices, out.notice_categories)  # (the one warning loop)
    finally:
        result_free(handle)
    _ = len(scalars)
    _ = len(meta[].names)  # (`names` / `kinds` are refs into it: named again, AGENTS.md part 6)
    return out^


def frozen_call(id: Int, var key: String, var first: FunctionArray, keys: List[String], values: List[SchemaValue],
                mut array_keys: List[String], mut arrays: List[FunctionArray]) raises -> FunctionOutputs:
    """lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4): ONE CALL of a frozen distribution's method
    (frozen_generated.mojo's `<Module>Frozen`): function `id` called with `first` under `key` (the method's own
    array, x or q) followed by the held arrays, and the held named values: exactly `function_call(id, keys, values,
    [key] + array_keys, [first] + arrays)`, so the same answer, bit for bit. The method's array is put in front of the
    held ones for the call and taken out again after it (no copy of a held array's elements; the lists are the
    frozen object's own, shifted in place), whether the call answers or raises."""
    array_keys.insert(0, key^)
    arrays.insert(0, first^)
    try:
        var got = function_call(id, keys, values, array_keys, arrays)
        _ = array_keys.pop(0)
        _ = arrays.pop(0)
        return got^
    except e:
        _ = array_keys.pop(0)
        _ = arrays.pop(0)
        raise e^


def frozen_held(array_keys: List[String], arrays: List[FunctionArray], name: String) -> Optional[FunctionArray]:
    """lane w805: a copy of the array a frozen distribution holds under `name`, none when it was not given (its `law`)."""
    for k in range(len(array_keys)):  # small-loop(the held arrays: at most five)
        if array_keys[k] == name:
            return arrays[k].copy()
    return None


def frozen_device(keys: List[String], values: List[SchemaValue]) -> Optional[String]:
    """lane w805: the device a frozen distribution holds, none when it was not given (its `law`)."""
    for k in range(len(keys)):  # small-loop(the held values: at most one)
        if keys[k] == "device":
            return values[k].text.copy()
    return None


def frozen_call_own(id: Int, var own_array_keys: List[String], var own_arrays: List[FunctionArray],
                    var own_keys: List[String], var own_values: List[SchemaValue], mut keys: List[String],
                    mut values: List[SchemaValue], mut array_keys: List[String],
                    mut arrays: List[FunctionArray]) raises -> FunctionOutputs:
    """lane w705b: ONE CALL of a frozen distribution's method that has optional arguments of its own (rvs' size and
    random_state, stats' moments, expect's lb and ub): function `id` called with the held arrays and named values, then
    the method's own. The own ones are put after the held ones for the call and taken out again after it, as
    `frozen_call` does with its one array, whether the call answers or raises."""
    var n_arrays = len(arrays)
    var n_values = len(values)
    array_keys.extend(own_array_keys^)
    arrays.extend(own_arrays^)
    keys.extend(own_keys^)
    values.extend(own_values^)
    try:
        var got = function_call(id, keys, values, array_keys, arrays)
        _frozen_restore(n_arrays, n_values, keys, values, array_keys, arrays)
        return got^
    except e:
        _frozen_restore(n_arrays, n_values, keys, values, array_keys, arrays)
        raise e^


def _frozen_restore(n_arrays: Int, n_values: Int, mut keys: List[String], mut values: List[SchemaValue],
                    mut array_keys: List[String], mut arrays: List[FunctionArray]):
    """The held arguments alone again: a method's own ones, after them, taken out."""
    while len(arrays) > n_arrays:  # small-loop(the method's own arrays: at most two)
        _ = arrays.pop()
        _ = array_keys.pop()
    while len(values) > n_values:  # small-loop(the method's own values: at most two)
        _ = values.pop()
        _ = keys.pop()
