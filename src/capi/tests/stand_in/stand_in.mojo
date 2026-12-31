# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORMS TEST'S STAND-IN LIBRARY, IN MOJO: the one library the nine forms tests load in place of the real one.

It exports the C functions of src/capi/mojolearn_core.h with their real names and argument lists (the C calling
convention, as src/capi/mojolearn_core_capi.mojo writes them), computes nothing, needs no GPU and runs no machine
learning: it RECORDS what each call was given and ANSWERS canned forms, so a forms test checks both directions of an
adapter: what it SENDS (the record) and what it READS (the answers). It is its own library root; it is not the Mojo
adapter (src/mojo_api/ is one of the nine adapters under test and reaches this library through the C functions).

What is written here is the generic engine only:
  * THE RECORD OF A CALL: one line per array ("array <key> dtype=<NAME> layout=<C|F|strided|sparse|table|device>
    rank=<r> shape=<e0>x<e1>.. sum=<s> first=<v> row0=<v>,.."; a strided array adds "strides=", "unit=", "count=",
    "flags=", a TEXT array "texts=a|b|", a table X its "pieces=" `_table_pieces`), one per named value ("value <key> kind=<NAME> [flags=<bits>] .." with its
    number and its 64 bits, integer, text, count, items, map or tree nodes), the call's head line first ("function
    <path>", "construct <name>", "member op=<op>", "form <path>", "load ..", "verify_run ..", "set_params"). Numbers
    are written exactly: an integral value below 10^17 as its digits ("6", "-0"), any other as the shortest text that
    reads back as the same float64 (core/float_text.mojo `schema_float_repr`, the core's own writer).
  * THE STATE TABLE: handles (generation << 32) | (slot + 1), every one above 2^32; a handle above 2^54 on asking
    (its slot word never a multiple of 4); a free of a handle that is not live answered 0 and counted; the values a
    construction or set_params gave, and the shape a fit leaves.
  * THE DISPATCHER: the function directory, the sizing call, the DST writes (1, 2, .. in the caller's dtype and
    layout, by the core's converter core/member_convert.mojo), the scalars, the canned RESULT fields, the method
    table (a class's own methods by their answer word: a Session's ids minted and kept with the shape they were made
    from, `_method_answer`), the fitted attributes of a fitted state (canned.json group "attributes", read by name; an
    assignment recorded and accepted for the canned "assignable" names; an attribute the core answers as a RESULT, a
    container's items, its group "attribute:<name>" whole, `_result_attribute`), the model bytes, the device word, the
    text buffer protocol, and DLPack / Arrow in and out (a tensor described by copying its fields, a caller's array lent
    over its own bytes and its release counted).
What it reuses from the core, unchanged: the RESULT store (core/result_store.mojo: every RESULT here is minted, read,
converted and freed by it), the RESULT readers (capi/result_c.mojo, the C library's own bodies), the refusal-as-RESULT
rule (core/refusal_result.mojo), the per-thread refusal slot (core/last_error.mojo), the float writer
(core/float_text.mojo), the dtype table (core/member_dtypes.mojo), the handshake words (capi/capi_abi.mojo,
core/member_schema_hash.mojo) and the two layout bodies an adapter calls before a call (core/text_fixed.mojo,
core/array_nested.mojo; the text column's own forms, core/text_column.mojo `text_column_lengths`).
What is data, not code: every canned value, word and RESULT field (src/capi/tests/stand_in/canned.json) and the schema
functions the typed tests call, with their arrays and outputs (src/capi/tests/stand_in/expected_calls.json, written
from the schema alone by tools/ops/gen_expected_calls.py). tools/ops/gen_stand_in.py turns both, and the header's
numbers, into this library's tables at build time, and exports every other header function as a refusal naming it
(so a C function added to the header is never missing here). tools/ops/stand_in_build.sh builds it.

Threads: the records, the states and the tables share one lock word (core/shared_slot.mojo); a refusal is per thread
(core/last_error.mojo). A RESULT's bytes live until mojolearn_result_free. Serial by nature: one call answers one call.
"""
from std.memory import bitcast, alloc
from core.result_store import ResultArray, FunctionResultPtr, result_mint, result_at, result_release_states
from core.result_array import result_shaped, RESULT_DTYPE_TEXT
from core.member_dtypes import MEMBER_I64, member_dtype_bytes
from core.member_convert import member_convert
from core.last_error import last_error_get, last_error_store
from core.refusal_result import refusal_result_fields, notice_result_fields
from core.float_text import schema_float_repr
from core.array_nested import array_nested  # lane w711: the layout entries answered by the core's own bodies
from core.table_matrix import table_matrix  # lane w711a: a table of numbers read as the matrix it is
from core.text_column import text_column_lengths
from core.text_fixed import text_fixed_open, text_fixed_column, text_fixed_values
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.sparse_write import sparse_write
from core.member_schema_hash import SCHEMA_HASH
from capi.capi_abi import CAPI_ABI_VERSION, CAPI_OK, CAPI_REFUSED, CAPI_ARGUMENTS
from capi.result_c import (
    result_c_get, result_c_shape, result_c_count, result_c_name, result_c_form, result_c_fields, result_c_read,
    result_c_notice, result_c_key,
)
# the C root's small pointer and text helpers (capi/result_c.mojo), not copies of them
from capi.result_c import _put, _put_or_skip as _put_if, _c_text

# @stand-in-generated-header-words (tools/ops/gen_stand_in.py writes the header's numbers here, as H_<NAME>)

comptime _STATES = 1024
comptime _PARAMS = 64
comptime _RESULT_TAG = 4611686018427387904  # bit 62: a RESULT handle (core/result_store.mojo), never a state's
comptime _HIGH_GENERATION = 4194304  # 2^22: a generation this high makes a handle above 2^54
# the flag bits a value kind word may carry (STRIDED 64, BOOLS 128, LENT 256, BASE1 512, UNTYPED 1024)
comptime _KIND_FLAGS = H_VALUE_STRIDED | H_VALUE_BOOLS | H_VALUE_LENT | H_VALUE_BASE1 | H_VALUE_UNTYPED
# the kept records: the last call, the last estimator call (stub.last), the last sizing call (stub.form), the last
# construction from another framework (stub.made)
comptime _LAST = 0
comptime _MEMBER = 1
comptime _FORM = 2
comptime _MADE = 3


# ---- the tables (filled once from the generated rows, then read only)


@fieldwise_init
struct _Canned(Copyable, Movable):
    """One canned RESULT field: its name, dtype, extents, word 14 (the time unit word, MOJOLEARN_FIELD_BYTES,
    MOJOLEARN_TEXT_FIXED, else -1) and its bytes as stored."""
    var name: String
    var dtype: Int
    var shape: List[Int]
    var unit: Int
    var data: List[UInt8]


@fieldwise_init
struct _Output(Copyable, Movable):
    """One output of a function: name, kind word, dtype, rank (-1 data-sized), call form, the DST extents, the rank
    of a schema output's canned field, its sparse mark, and its scalar (a number, or a word: "counter:<name>",
    "state:<class>", "high_state:<class>")."""
    var name: String
    var kind: Int
    var dtype: Int
    var rank: Int
    var form: Int
    var e0: Int
    var e1: Int
    var answer_rank: Int
    var sparse: Bool
    var scalar_word: String
    var scalar_number: Float64


@fieldwise_init
struct _Function(Copyable, Movable):
    """One function of the directory: its path, whether it is one of the schema's (a typed entry), how its RESULT is
    answered ("record", "slot:<which>", "canned", "refuse", "schema"), whether its call replaces the record of the
    last call and the record of the last sizing call, its arrays and its outputs."""
    var path: String
    var schema: Bool
    var answer: String
    var keep_record: Bool
    var keep_form: Bool
    var array_names: List[String]
    var array_optional: List[Bool]
    var outputs: List[_Output]


@fieldwise_init
struct _MethodOutput(Copyable, Movable):
    """One output of a RESULT method: name, dtype, rank, the keyword whose false value leaves it absent ("" none)."""
    var name: String
    var dtype: Int
    var rank: Int
    var absent_when_false: String


@fieldwise_init
struct _Method(Copyable, Movable):
    """One method of the method table: its op, input bits, output form and rank, its query word (-1 none), the width
    rule of its rows ("1", "cols" or "2"), the dtype and call form of its coming call, the canned group of a RESULT
    method and its outputs; `cls` the one class that has it ("" every class), `answer` how a call of it is answered
    when it is not by the generic rule ("" the generic rule; "mint" a new id in its dst, "tensor" a new id that keeps
    the shape of the call's first array, "state:<class>" a new state's (family, handle) in its dst, "values" a float32
    field of the shape kept for the id the call's first value names, "scalar" `number` in *value, "canned" the whole
    canned group, "none" nothing) and `number` its scalar (`_method_answer`)."""
    var name: String
    var op: Int
    var inputs: Int
    var output: Int
    var rank: Int
    var query: Int
    var width: String
    var call_dtype: Int
    var call_form: Int
    var group: String
    var outputs: List[_MethodOutput]
    var cls: String
    var answer: String
    var number: Float64


@fieldwise_init
struct _Sized(Copyable, Movable):
    """A schema output answered as bytes sized by the call: the element count of the call's array `array` times the
    bytes canned.json gives the call's TEXT value `value` (array_astype)."""
    var path: String
    var output: String
    var array: String
    var value: String
    var words: List[String]
    var widths: List[Int]


def _hex_nibble(c: Int) -> Int:
    if c >= 48 and c <= 57:
        return c - 48
    if c >= 97 and c <= 102:
        return c - 87
    if c >= 65 and c <= 70:
        return c - 55
    return 0


struct _Table(Defaultable, Movable):
    """The stand-in's tables, built by the generated rows (`_stand_in_table_fill`) through the methods below."""
    var functions: List[_Function]
    var methods: List[_Method]
    var group_names: List[String]
    var groups: List[List[_Canned]]
    var word_keys: List[String]
    var word_values: List[String]
    var sized: List[_Sized]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.functions = List[_Function]()
        self.methods = List[_Method]()
        self.group_names = List[String]()
        self.groups = List[List[_Canned]]()
        self.word_keys = List[String]()
        self.word_values = List[String]()
        self.sized = List[_Sized]()

    def sized_answer(mut self, var path: String, var output: String, var array: String, var value: String):
        self.sized.append(_Sized(path^, output^, array^, value^, List[String](), List[Int]()))

    def sized_width(mut self, var word: String, width: Int):
        var at = len(self.sized) - 1
        self.sized[at].words.append(word^)
        self.sized[at].widths.append(width)

    def function(mut self, var path: String, schema: Bool, var answer: String, keep_record: Bool, keep_form: Bool):
        self.functions.append(_Function(path^, schema, answer^, keep_record, keep_form, List[String](), List[Bool](),
                                        List[_Output]()))

    def array(mut self, var name: String, optional: Bool):
        var at = len(self.functions) - 1
        self.functions[at].array_names.append(name^)
        self.functions[at].array_optional.append(optional)

    def output(mut self, var name: String, kind: Int, dtype: Int, rank: Int, form: Int, e0: Int, e1: Int,
               answer_rank: Int, sparse: Bool, var scalar_word: String, scalar_number: Float64):
        var at = len(self.functions) - 1
        self.functions[at].outputs.append(_Output(name^, kind, dtype, rank, form, e0, e1, answer_rank, sparse,
                                                  scalar_word^, scalar_number))

    def method(mut self, var name: String, op: Int, inputs: Int, output: Int, rank: Int, query: Int, var width: String,
               call_dtype: Int, call_form: Int, var group: String, var cls: String, var answer: String,
               number: Float64):
        self.methods.append(_Method(name^, op, inputs, output, rank, query, width^, call_dtype, call_form, group^,
                                    List[_MethodOutput](), cls^, answer^, number))

    def method_output(mut self, var name: String, dtype: Int, rank: Int, var absent_when_false: String):
        self.methods[len(self.methods) - 1].outputs.append(_MethodOutput(name^, dtype, rank, absent_when_false^))

    def group(mut self, var name: String):
        self.group_names.append(name^)
        self.groups.append(List[_Canned]())

    def field(mut self, var name: String, dtype: Int, rank: Int, e0: Int, e1: Int, e2: Int, unit: Int, hex: String):
        """A canned field of the last group: extents e0 .. e(rank-1), its bytes as hex digits."""
        var shape = List[Int]()
        if rank > 0:
            shape.append(e0)
        if rank > 1:
            shape.append(e1)
        if rank > 2:
            shape.append(e2)
        var digits = hex.as_bytes()
        var data = List[UInt8](capacity=len(digits) // 2)
        var k = 0
        while k + 1 < len(digits):  # small-loop(the bytes of one canned field)
            data.append(UInt8(_hex_nibble(Int(digits[k])) * 16 + _hex_nibble(Int(digits[k + 1]))))
            k += 2
        self.groups[len(self.groups) - 1].append(_Canned(name^, dtype, shape^, unit, data^))

    def word(mut self, var key: String, var value: String):
        self.word_keys.append(key^)
        self.word_values.append(value^)


# ---- the process state: the records, the states, the tables, one lock word


struct _State(Copyable, Defaultable, Movable):
    """One slot of the state table: live, its generation, its class, the values it was given (by key: kind without
    its flags, number, integer, text and whether a text was given) and the shape a fit left."""
    var live: Bool
    var gen: Int
    var cls: String
    var keys: List[String]
    var kinds: List[Int]
    var numbers: List[Float64]
    var integers: List[Int]
    var texts: List[String]
    var has_text: List[Bool]
    var fitted: Bool
    var features: Int
    var outputs: Int
    # the ids a class-specific method minted on this state (a Session's tensors and optimizers): the last id given,
    # and per id kept _TENSOR_WORDS words (the id, the rank of the array it was made from, -1 none, its 8 extents).
    # Storage of what was sent, never a computation (`_tensor_mint`, `_tensor_shape`)
    var minted: Int
    var tensors: List[Int]

    def __init__(out self):
        self.live = False
        self.gen = 0
        self.cls = String("")
        self.keys = List[String]()
        self.kinds = List[Int]()
        self.numbers = List[Float64]()
        self.integers = List[Int]()
        self.texts = List[String]()
        self.has_text = List[Bool]()
        self.fitted = False
        self.features = 0
        self.outputs = 0
        self.minted = 0
        self.tensors = List[Int]()

    def clear_values(mut self):
        self.keys = List[String]()
        self.kinds = List[Int]()
        self.numbers = List[Float64]()
        self.integers = List[Int]()
        self.texts = List[String]()
        self.has_text = List[Bool]()
        self.minted = 0
        self.tensors = List[Int]()

    def set_value(mut self, key: String, kind: Int, number: Float64, integer: Int, text: String, has_text: Bool):
        """Keep the value `key` (replaced when held; at most _PARAMS keys, as the C form kept)."""
        var at = -1
        for i in range(len(self.keys)):  # small-loop(the values one state holds)
            if self.keys[i] == key:
                at = i
        if at < 0:
            if len(self.keys) >= _PARAMS:
                return
            self.keys.append(key.copy())
            self.kinds.append(kind)
            self.numbers.append(number)
            self.integers.append(integer)
            self.texts.append(text.copy())
            self.has_text.append(has_text)
            return
        self.kinds[at] = kind
        self.numbers[at] = number
        self.integers[at] = integer
        self.texts[at] = text.copy()
        self.has_text[at] = has_text


struct _StandIn(Defaultable, Movable):
    var lock: List[Int64]
    var filled: Bool
    var table: _Table
    var records: List[String]
    var double_frees: Int
    var states: List[_State]
    # the exports of a caller's array (mojolearn_dlpack_lend / _arrow_lend) made, and the releases of them called
    # (the caller's release(context), once per export: stub.lends answers both)
    var lends: Int
    var lend_releases: Int

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.filled = False
        self.table = _Table()
        self.records = List[String](length=4, fill=String(""))
        self.double_frees = 0
        self.states = List[_State](length=_STATES, fill=_State())
        self.lends = 0
        self.lend_releases = 0


comptime _SLOT = SharedSlot[_StandIn, "MojolearnStandInFormsV5", 5]
comptime _SlotPtr = Pointer[_StandIn, MutUntrackedOrigin]


def _lock_word(slot: _SlotPtr) -> MutPointer[Int64, MutUntrackedOrigin]:
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())


def _stand_in() raises -> _SlotPtr:
    """The process state, its tables filled on first use (under the lock; read only after)."""
    var slot = _SLOT.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    if not slot[].filled:
        _stand_in_table_fill(slot[].table)
        slot[].filled = True
    shared_slot_unlock(word)
    return slot


def _keep(which: Int, record: String) raises:
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    slot[].records[which] = record.copy()
    shared_slot_unlock(word)


def _kept(which: Int) raises -> String:
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var text = slot[].records[which].copy()
    shared_slot_unlock(word)
    return text^


def _words(key: String) raises -> String:
    """The canned word `key` (canned.json "words")."""
    var slot = _stand_in()
    for i in range(len(slot[].table.word_keys)):  # small-loop(the canned words: a few dozen)
        if slot[].table.word_keys[i] == key:
            return slot[].table.word_values[i].copy()
    raise Error("RuntimeError: mojolearn stub library: no canned word '" + key + "' (src/capi/tests/stand_in/canned.json)")


def _group(name: String) raises -> List[ResultArray]:
    """The canned RESULT fields of group `name` (a stub.* function's path, or a named group)."""
    var slot = _stand_in()
    var out = List[ResultArray]()
    for g in range(len(slot[].table.group_names)):  # small-loop(the canned groups: a couple of dozen)
        if slot[].table.group_names[g] == name:
            for k in range(len(slot[].table.groups[g])):  # small-loop(one group's fields)
                out.append(_canned_field(slot[].table.groups[g][k], String("")))
    return out^


def _canned_field(c: _Canned, prefix: String) -> ResultArray:
    if c.dtype == H_DTYPE_NONE:
        return ResultArray(prefix + c.name, H_DTYPE_NONE, 0, 0, 0, List[UInt8]())
    var field = result_shaped(prefix + c.name, c.dtype, c.shape, c.data.copy())
    field.unit = c.unit
    return field^


# ---- the caller's words, texts and the text buffer protocol


def _fail(rc: Int, var text: String) -> Int:
    """Keep `text` AS GIVEN as this thread's refusal (core/last_error.mojo) and answer `rc`."""
    last_error_store(text^)
    return rc


def _word(address: Int, index: Int) -> Int:
    """Word `index` of the caller's int64 (or pointer) array at `address`."""
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[index])


def _f64(address: Int, index: Int) -> Float64:
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[index]


def _bytes_at(address: Int, n: Int) -> List[UInt8]:
    var bytes = List[UInt8](capacity=n)
    if address == 0:
        return bytes^
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    for i in range(n):  # small-loop(the bytes of one text or blob)
        bytes.append(src[i])
    return bytes^


def _c_len(address: Int) -> Int:
    if address == 0:
        return 0
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var n = 0
    while src[n] != 0:  # small-loop(the bytes of one NUL-ended text)
        n += 1
    return n


def _text_of(var bytes: List[UInt8]) -> String:
    var text = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)
    return text^


def _text_out(what: String, text: String, buf: Int, cap: Int, length: Int) -> Int:
    """THE TEXT BUFFER PROTOCOL: *length first; buf NULL asks the length; a short buffer refused, nothing written."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    _put_if(length, n)
    if buf == 0:
        return CAPI_OK
    if cap < n + 1:
        return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn core C API: " + what + ": the buffer holds " + String(cap)
            + " bytes, the text needs " + String(n + 1) + " with its NUL")
    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)
    for k in range(n):  # small-loop(the bytes of one text)
        dst[k] = bytes[k]
    dst[n] = 0
    return CAPI_OK


def _hex_digit(v: Int) -> String:
    return chr(48 + v) if v < 10 else chr(87 + v)


def _hex16(bits: UInt64) -> String:
    """The 16 lower-case hex digits of a 64-bit word."""
    var out = String("")
    for k in range(16):  # small-loop(16 nibbles)
        out += _hex_digit(Int((bits >> UInt64(60 - 4 * k)) & UInt64(15)))
    return out^


def _esc_bytes(bytes: List[UInt8], first: Int, n: Int) -> String:
    """Bytes as the record shows a text: printable ASCII as is, '\\', '|' and any other byte as \\xNN."""
    var out = String("")
    for k in range(first, first + n):  # small-loop(the bytes of one recorded text)
        var c = Int(bytes[k])
        if c >= 0x20 and c < 0x7F and c != 0x5C and c != 0x7C:
            out += chr(c)
        else:
            out += "\\x" + _hex_digit(c >> 4) + _hex_digit(c & 15)
    return out^


def _esc_at(address: Int, n: Int) -> String:
    var bytes = _bytes_at(address, n)
    return _esc_bytes(bytes, 0, len(bytes))


def _number(v: Float64) -> String:
    """`v` exactly: an integral value below 10^17 as its digits (-0.0 is "-0"), any other as the shortest text that
    reads back as the same float64 (the core's writer)."""
    if v == v and v > -1.0e17 and v < 1.0e17:
        var k = Int(v)
        if Float64(k) == v:
            if k == 0 and bitcast[DType.uint64](v) != UInt64(0):
                return String("-0")
            return String(k)
    return schema_float_repr(v)


# ---- elements


def _item(d: Int) -> Int:
    """The bytes of one element of dtype `d` (the core's table; DATETIME_F64 8; ESTIMATOR, NONE none)."""
    if d < 0 or d > 255:
        return 0
    if d == H_DTYPE_DATETIME_F64:
        return 8
    return member_dtype_bytes(d)


def _elem_value(p: Int, d: Int) -> Float64:
    """The element at address `p` as a double (a complex element: its real part); NaN for a dtype with none."""
    if d == H_DTYPE_F32 or d == H_DTYPE_C64:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == H_DTYPE_F64 or d == H_DTYPE_C128 or d == H_DTYPE_DATETIME_F64:
        return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=p)[]
    if d == H_DTYPE_I32 or d == H_DTYPE_BOOL32:
        return Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=p)[])
    if (d == H_DTYPE_I64 or d == H_DTYPE_DATETIME_NS or d == H_DTYPE_DATETIME or d == H_DTYPE_TIMEDELTA
            or d == H_DTYPE_ESTIMATOR):
        return Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == H_DTYPE_U8 or d == H_DTYPE_BOOL:
        return Float64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == H_DTYPE_I8:
        return Float64(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == H_DTYPE_I16:
        return Float64(MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == H_DTYPE_U16:
        return Float64(MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == H_DTYPE_U32:
        return Float64(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == H_DTYPE_U64:
        return Float64(MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == H_DTYPE_F16:
        var h = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=p)[]
        return bitcast[DType.float16](h).cast[DType.float64]()
    if d == H_DTYPE_BF16:
        var h = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=p)[]
        return bitcast[DType.bfloat16](h).cast[DType.float64]()
    var zero = Float64(0.0)
    return zero / zero


def _offset(coord: List[Int], ext: List[Int], strides: List[Int], rank: Int, column_major: Bool, item: Int) -> Int:
    """The byte offset of element `coord`: by the byte strides when given, else dense C order (F order: rank 2)."""
    var off = 0
    if len(strides) > 0:
        for a in range(rank):  # small-loop(the axes: at most 8)
            off += coord[a] * strides[a]
        return off
    if column_major and rank == 2:
        return (coord[1] * ext[0] + coord[0]) * item
    for a in range(rank):  # small-loop(the axes: at most 8)
        off = off * ext[a] + coord[a]
    return off * item


def _coords(i: Int, ext: List[Int], rank: Int, mut coord: List[Int]):
    var rem = i
    var a = rank - 1
    while a >= 0:  # small-loop(the axes, last fastest)
        var e = ext[a] if ext[a] != 0 else 1
        coord[a] = rem % e
        rem //= e
        a -= 1


def _count(ext: List[Int], rank: Int) -> Int:
    var count = 1
    for a in range(rank):  # small-loop(the axes)
        count *= ext[a]
    return count


def _summary(data: Int, dtype: Int, rank: Int, ext: List[Int], strides: List[Int], column_major: Bool) -> String:
    """' sum=<s> first=<v>' and, for rank 2, ' row0=<v>,..' of one array's elements ("" with no element bytes)."""
    var item = _item(dtype)
    if data == 0 or item == 0 or dtype == H_DTYPE_TEXT:
        return String("")
    var count = _count(ext, rank)
    var total = Float64(0.0)
    var coord = List[Int](length=8, fill=0)
    for i in range(count):  # small-loop(the elements of one recorded array: the forms tests send a handful)
        _coords(i, ext, rank, coord)
        total += _elem_value(data + _offset(coord, ext, strides, rank, column_major, item), dtype)
    var out = " sum=" + _number(total)
    if count > 0:
        out += " first=" + _number(_elem_value(data, dtype))
    if rank == 2 and count > 0:
        out += " row0="
        var c = List[Int](length=8, fill=0)
        for j in range(ext[1]):  # small-loop(the first row's columns)
            c[1] = j
            if j > 0:
                out += ","
            out += _number(_elem_value(data + _offset(c, ext, strides, 2, column_major, item), dtype))
    return out^


def _texts(data: Int, count: Int) -> String:
    """' texts=a|b|..' of `count` NUL-ended texts back to back at `data`."""
    var out = String(" texts=")
    var p = data
    for i in range(count):  # small-loop(the texts of one TEXT array or value)
        if p == 0:
            break
        var n = _c_len(p)
        if i > 0:
            out += "|"
        out += _esc_at(p, n)
        p += n + 1
    return out^


def _column_texts(data: Int, offsets: Int, width: Int, count: Int) -> String:
    """' texts=a|b|..' of a TEXT COLUMN's `count` values (lane w663): value k is the bytes [offsets[k], offsets[k + 1])
    at `data`, the offsets int32 (`width` 4) or int64 (8)."""
    var out = String(" texts=")
    for i in range(count):  # small-loop(the values of one column value)
        var lo = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=offsets)[i]) if width == 8 else Int(
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=offsets)[i])
        var hi = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=offsets)[i + 1]) if width == 8 else Int(
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=offsets)[i + 1])
        if i > 0:
            out += "|"
        out += _esc_at(data + lo, hi - lo)
    return out^


def _shape_text(rank: Int, ext: List[Int]) -> String:
    var out = " rank=" + String(rank) + " shape="
    for a in range(rank):  # small-loop(the axes)
        if a > 0:
            out += "x"
        out += String(ext[a])
    return out^


def _extents(address: Int, rank: Int) -> List[Int]:
    """The 8 extents of an array whose shape the caller gave at `address` (rank of them; the rest 0)."""
    var ext = List[Int](length=8, fill=0)
    if address == 0:
        return ext^
    for a in range(min(max(rank, 0), 8)):  # small-loop(the axes)
        ext[a] = _word(address, a)
    return ext^


def _rank8(rank: Int) -> Int:
    return 0 if rank < 0 else (8 if rank > 8 else rank)


def _strided_parts(desc: Int, mut ext: List[Int], mut strides: List[Int]) -> Int:
    """A mojolearn_strided's extents (words 6 .. 13) and byte strides (14 .. 21); answers its rank (0 .. 8)."""
    for a in range(8):  # small-loop(eight words each)
        ext[a] = _word(desc, 6 + a)
        strides[a] = _word(desc, 14 + a)
    return _rank8(_word(desc, 2))


comptime _COLUMN_WORDS = 12  # the int64 words of one mojolearn_column (src/capi/mojolearn_core.h)


def _piece_kind_name(kind: Int) -> String:
    if kind == H_COLUMN_NUMBERS:
        return String("NUMBERS")
    if kind == H_COLUMN_CELLS:
        return String("CELLS")
    if kind == H_COLUMN_FIXED_TEXT:
        return String("FIXED_TEXT")
    if kind == H_COLUMN_ARROW:
        return String("ARROW")
    if kind == H_COLUMN_CODES:
        return String("CODES")
    return "KIND" + String(kind)


def _cell_letter(tag: Int) -> String:
    """One CELLS row's tag as the record's letter: I integer, R real, T text, N none, A NA, W wide, O overflow, B bad
    text, X any other."""
    if tag == H_CELL_INTEGER:
        return String("I")
    if tag == H_CELL_REAL:
        return String("R")
    if tag == H_CELL_TEXT:
        return String("T")
    if tag == H_CELL_NONE:
        return String("N")
    if tag == H_CELL_NA:
        return String("A")
    if tag == H_CELL_WIDE:
        return String("W")
    if tag == H_CELL_OVERFLOW:
        return String("O")
    if tag == H_CELL_BAD_TEXT:
        return String("B")
    return String("X")


def _table_pieces(table: Int) -> String:
    """The pieces of a table X as the record shows them: " pieces=<KIND>@<feature>:<rows>[:<flags>][:<tags>],..", in
    the order given, read from the mojolearn_table and mojolearn_column words as the header lays them (a CODES or
    FIXED_TEXT piece adds its flags word; a CELLS piece its first eight rows' tags, `_cell_letter`). Nothing is
    converted or checked: which piece a language's column becomes is what a forms test reads here."""
    var n = _word(table, 2)
    var pieces = _word(table, 3)
    var text = String(" pieces=")
    for p in range(n):  # small-loop(the table's pieces)
        var at = pieces + p * 8 * _COLUMN_WORDS
        var kind = _word(at, 0)
        if p > 0:
            text += ","
        text += _piece_kind_name(kind) + "@" + String(_word(at, 1)) + ":" + String(_word(at, 2))
        if kind == H_COLUMN_CODES or kind == H_COLUMN_FIXED_TEXT:
            text += ":" + String(_word(at, 3))
        if kind == H_COLUMN_CELLS and _word(at, 4) != 0:
            var tags = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=_word(at, 4))
            text += ":"
            for r in range(min(_word(at, 2), 8)):  # small-loop(at most eight rows' tags)
                text += _cell_letter(Int(tags[r]))
    return text^


def _describe_array(key: String, data: Int, rank: Int, ext_in: List[Int], dtype_word: Int) -> String:
    """One array of a call as the record shows it, its dtype word read as the header defines it."""
    var out = "array " + key
    if data == 0 and rank == 0:
        return out + " none\n"
    if (dtype_word & H_LAYOUT_DLPACK) != 0:
        # lane w687 (ABI 17, the direct form): the DLPack tensor itself; described here as the core describes it
        # (`_stand_in_describe`) and recorded as "layout=dlpack" (with "versioned=1" / "inout=1" when the word says so)
        # followed by the description's own record, so a forms test sees what the adapter sent
        var desc = List[Int64](length=26, fill=Int64(0))
        var at = Int(desc.unsafe_ptr())
        var rc = 1
        try:
            rc = _stand_in_describe(data, dtype_word & H_DLPACK_VERSIONED, at, at + 22 * 8)
        except:
            rc = 1
        var head = out + " layout=dlpack" + (" versioned=1" if (dtype_word & H_DLPACK_VERSIONED) != 0 else "") + (
            " inout=1" if (dtype_word & H_ARRAY_INOUT) != 0 else "")
        if rc != 0:
            return head + " refused\n"
        var inner = _describe_array(String(""), at, Int(desc[24]), List[Int](length=8, fill=0), Int(desc[22]))
        # lane w701a: a tensor the core never writes (info word 1: READ_ONLY, or a lend given MOJOLEARN_DLPACK_READ_ONLY)
        # ends its line with "read_only=1", so a forms test sees that an adapter lent a value it never changes as one
        var tail = String(" read_only=1\n") if Int(desc[23]) == 0 else String("\n")
        _ = desc^  # (named after the description's last read)
        # the inner record is "array " + "" + " dtype=..." + newline: its rest after the six bytes "array "
        return head + String(inner[byte=6:inner.byte_length() - 1]) + tail
    if (dtype_word & H_LAYOUT_STRIDED) != 0 and (dtype_word & 255) == H_DTYPE_TEXT:
        # lane w712: DESCRIBED TEXTS (mojolearn_strided's `count` their byte count), read as the plain TEXT array the
        # core makes of them, with "bytes=<count>": a forms test sees that the adapter states the byte count, by which the
        # core refuses a text holding a NUL
        var ext = List[Int](length=8, fill=0)
        var strides = List[Int](length=8, fill=0)
        var r = _strided_parts(data, ext, strides)
        out += " dtype=TEXT layout=" + ("F" if (dtype_word & H_LAYOUT_COLUMN_MAJOR) != 0 else "C") + _shape_text(r, ext)
        return out + " bytes=" + String(_word(data, 5)) + _texts(_word(data, 0), ext[0] * (ext[1] if r == 2 else 1)) + "\n"
    if (dtype_word & H_LAYOUT_STRIDED) != 0:
        var ext = List[Int](length=8, fill=0)
        var strides = List[Int](length=8, fill=0)
        var r = _strided_parts(data, ext, strides)
        var dtype = _word(data, 1)
        var flags = _word(data, 4)
        var count = _word(data, 5)
        out += " dtype=" + _dtype_word_name(dtype) + " layout=strided" + _shape_text(r, ext) + " strides="
        for a in range(r):  # small-loop(the axes)
            if a > 0:
                out += ","
            out += String(strides[a])
        out += " unit=" + String(_word(data, 3)) + " count=" + String(count) + " flags=" + String(flags)
        if (flags & H_STRIDED_IMAG_PLANE) != 0:
            # split complex (MATLAB / Octave): data the real plane at the strides of ONE part, count the imaginary
            # plane's address (0: every imaginary part 0); the summary is the real plane's
            out += " imag=" + ("plane" if count != 0 else "zero")
            out += _summary(_word(data, 0), H_DTYPE_F32 if dtype == H_DTYPE_C64 else H_DTYPE_F64, r, ext, strides,
                            False)
        elif (flags & H_STRIDED_SWAP) == 0:
            out += _summary(_word(data, 0), dtype, r, ext, strides, False)
        return out + "\n"
    if (dtype_word & H_LAYOUT_SPARSE) != 0:
        var layout = _word(data, 0)
        var fmt = String("csr") if layout == H_SPARSE_CSR else (String("csc") if layout == H_SPARSE_CSC else String("coo"))
        var values = _word(data, 4)
        var flags = _word(data, 10)
        out += " layout=sparse format=" + fmt + " rows=" + String(_word(data, 1)) + " cols=" + String(_word(data, 2))
        out += " nnz=" + String(_word(data, 3)) + " data=" + (_dtype_word_name(_word(data, 5)) if values != 0 else
            String("PATTERN")) + " index=" + _dtype_word_name(_word(data, 7)) + " pointer="
        out += _dtype_word_name(_word(data, 9)) + " flags=" + String(flags)
        # SPARSE_COUNTED: the three counts after the twelve words, as the adapter gave them (the core, not the adapter,
        # refuses counts that disagree with the shape and nnz)
        var counted = (flags & H_SPARSE_COUNTED) != 0
        if counted:
            out += " counts=" + String(_word(data, 12)) + "," + String(_word(data, 13)) + "," + String(_word(data, 14))
        if values != 0 and (flags & H_SPARSE_STRIDED_PARTS) == 0:
            var n = List[Int](length=8, fill=0)
            n[0] = _word(data, 3)
            if counted and _word(data, 14) < n[0]:
                n[0] = _word(data, 14)  # never past the lent data
            out += _summary(values, _word(data, 5), 1, n, List[Int](), False)
        return out + "\n"
    if (dtype_word & H_X_TABLE) != 0:
        out += " layout=table" + _shape_text(_rank8(rank), ext_in)
        if data != 0:
            out += _table_pieces(data)
        return out + "\n"
    if (dtype_word & H_LAYOUT_DEVICE) != 0:
        return out + " layout=device dtype=" + _dtype_word_name(dtype_word & 255) + "\n"
    var column_major = (dtype_word & H_LAYOUT_COLUMN_MAJOR) != 0
    var dtype = dtype_word & 255
    var r = _rank8(rank)
    out += " dtype=" + _dtype_word_name(dtype) + " layout=" + ("F" if column_major else "C") + _shape_text(r, ext_in)
    if (dtype_word & H_ARRAY_INOUT) != 0:
        out += " inout=1"
    if dtype == H_DTYPE_TEXT:
        out += _texts(data, ext_in[0] if r >= 1 else 1)
    else:
        out += _summary(data, dtype, r, ext_in, List[Int](), column_major)
    return out + "\n"


def _map_number(v: Float64) -> String:
    return "n:" + _number(v)


def _map_text(bytes: List[UInt8], first: Int, n: Int) -> String:
    return "t:" + _esc_bytes(bytes, first, n)


def _dict_map(n: Int, text: Int, tuple: Int) -> String:
    """THE MAPPING OF A DICT: ' map=' then '<key>=<value>;' per entry, each 'n:<number>' or 't:<text>' ('?' for
    anything else). Numeric keys: `tuple` holds the n keys then the n values; text keys: '\\x1f'-separated, their text
    values after '\\x1e'."""
    var out = String(" map=")
    if n <= 0:
        return out^
    if text == 0:
        if tuple != 0:
            for k in range(n):  # small-loop(the entries of one dict value)
                out += _map_number(_f64(tuple, k)) + "=" + _map_number(_f64(tuple, n + k)) + ";"
        return out^
    var bytes = _bytes_at(text, _c_len(text))
    var size = len(bytes)
    var values_at = -1
    for i in range(size):  # small-loop(the bytes of one dict's key text)
        if bytes[i] == 0x1E:
            values_at = i + 1
            break
    var key = 0
    var val = values_at
    for k in range(n):  # small-loop(the entries of one dict value)
        var key_end = key
        while key_end < size and bytes[key_end] != 0x1F and bytes[key_end] != 0x1E:  # small-loop(one key's bytes)
            key_end += 1
        out += _map_text(bytes, key, key_end - key) + "="
        var val_end = val
        if val >= 0:
            while val_end < size and bytes[val_end] != 0x1F:  # small-loop(one value's bytes)
                val_end += 1
        if val >= 0 and val_end > val:
            out += _map_text(bytes, val, val_end - val)
        elif tuple != 0:
            out += _map_number(_f64(tuple, k))
        else:
            out += "?"
        out += ";"
        key = key_end + 1 if key_end < size and bytes[key_end] == 0x1F else key_end
        if val >= 0:
            val = val_end + 1 if val_end < size and bytes[val_end] == 0x1F else val_end
    return out^


def _tree(n_in: Int, w: Int, d: Int, t: Int) -> String:
    """A TREE value: ' nodes=' one item per node ('i<int>', 'f<float>', 'b<0|1>', 't<text>', 'n', 'e<handle>',
    'L<count>', 'T<count>', 'D<count>', 'A<item>', '#<tensor>', '?<kind>'), and for a DICT root its ' map='."""
    if n_in <= 0 or w == 0:
        return String("")
    var n = n_in if n_in <= 4096 else 4096
    var off = List[Int](length=n, fill=0)
    var at = 0
    for j in range(n):  # small-loop(the nodes of one tree value)
        off[j] = at
        if t == 0:
            continue
        if (_word(w, 2 * j) & 255) == H_VALUE_TEXT and _word(w, 2 * j + 1) > 0:
            at += _word(w, 2 * j + 1)
        else:
            at += _c_len(t + at) + 1
    var out = String(" nodes=")
    for j in range(n):  # small-loop(the nodes of one tree value)
        var kind = _word(w, 2 * j) & 255
        var count = _word(w, 2 * j) >> 8
        var v = _f64(d, j) if d != 0 else Float64(0.0)
        if j > 0:
            out += ","
        if kind == H_VALUE_INT:
            out += "i" + String(_word(w, 2 * j + 1))
        elif kind == H_VALUE_FLOAT:
            out += "f" + _number(v)
        elif kind == H_VALUE_BOOL:
            out += "b" + ("1" if v != 0.0 else "0")
        elif kind == H_VALUE_TEXT:
            out += "t"
            if t != 0:
                var len_word = _word(w, 2 * j + 1)
                out += _esc_at(t + off[j], len_word - 1 if len_word > 0 else _c_len(t + off[j]))
        elif kind == H_VALUE_NONE:
            out += "n"
        elif kind == H_VALUE_ESTIMATOR:
            out += "e" + String(_word(w, 2 * j + 1))
        elif kind == H_TREE_LIST:
            out += "L" + String(count)
        elif kind == H_TREE_TUPLE:
            out += "T" + String(count)
        elif kind == H_TREE_DICT:
            out += "D" + String(count)
        elif kind == H_TREE_ARRAY:
            out += "A" + String(_word(w, 2 * j + 1))
        elif kind == H_TREE_TENSOR:
            out += "#" + String(_word(w, 2 * j + 1))  # lane w885: a session's tensor, by its id
        elif kind == H_TREE_BIGINT:
            # an integer outside int64: 'B' and its decimal spelling as sent
            out += "B"
            if t != 0:
                out += _esc_at(t + off[j], _c_len(t + off[j]))
        else:
            out += "?" + String(kind)
    if (_word(w, 0) & 255) == H_TREE_DICT:
        var entries = _word(w, 0) >> 8
        out += " map="
        var e = 0
        while e < entries and 2 + 2 * e < n + 1:  # small-loop(the root dict's entries)
            for p in range(2):  # small-loop(a key and its value)
                var j = 1 + 2 * e + p
                if j >= n:
                    break
                var kind = _word(w, 2 * j) & 255
                var v = _f64(d, j) if d != 0 else Float64(0.0)
                if kind == H_VALUE_INT:
                    out += _map_number(Float64(_word(w, 2 * j + 1)))
                elif kind == H_VALUE_FLOAT or kind == H_VALUE_BOOL:
                    out += _map_number(v)
                elif kind == H_VALUE_TEXT and t != 0:
                    var len_word = _word(w, 2 * j + 1)
                    out += "t:" + _esc_at(t + off[j], len_word - 1 if len_word > 0 else _c_len(t + off[j]))
                else:
                    out += "?"
                out += "=" if p == 0 else ";"
            e += 1
    return out^


def _describe_value(i: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int, tuples: Int,
                    handles: Int) -> String:
    """One named value of a call as the record shows it."""
    var word = _word(kinds, i)
    var flags = word & _KIND_FLAGS
    var kind = word & ~_KIND_FLAGS
    var key = _c_text(_word(keys, i)) if keys != 0 else String("")
    var out = "value " + key + " kind=" + _value_kind_name(kind)
    if flags != 0:
        out += " flags=" + String(flags)
    var number = _f64(numbers, i) if numbers != 0 else Float64(0.0)
    var integer = _word(integers, i) if integers != 0 else 0
    var text = _word(texts, i) if texts != 0 else 0
    var tuple = _word(tuples, i) if tuples != 0 else 0
    var handle = _word(handles, i) if handles != 0 else 0
    if kind == H_VALUE_INT:
        out += " integer=" + String(integer if integers != 0 else Int(number))
        if (flags & H_VALUE_UNTYPED) != 0 and text != 0 and _c_len(text) > 0:
            # an integer outside int64 (UNTYPED | INT): its spelling as sent; a plain INT's text word is not read
            out += " text=" + _esc_at(text, _c_len(text))
    elif kind == H_VALUE_FLOAT or kind == H_VALUE_BOOL:
        # the number and its 64 bits (a NaN's payload and sign, -0.0)
        out += " number=" + _number(number) + " bits=" + _hex16(bitcast[DType.uint64](number))
    elif kind == H_VALUE_TEXT or kind == H_VALUE_CALLABLE or kind == H_VALUE_OBJECT:
        out += " text="
        if text != 0:
            out += _esc_at(text, _c_len(text))
    elif kind == H_VALUE_NONE:
        pass
    elif kind == H_VALUE_ESTIMATOR:
        out += " handle=" + String(integer)
    elif kind == H_VALUE_NUMBERS or kind == H_VALUE_ARRAY:
        if (flags & H_VALUE_STRIDED) != 0:
            out += " strided=1"
            if tuple != 0:
                var ext = List[Int](length=8, fill=0)
                var strides = List[Int](length=8, fill=0)
                var r = _strided_parts(tuple, ext, strides)
                out += " dtype=" + _dtype_word_name(_word(tuple, 1)) + _shape_text(r, ext)
                out += _summary(_word(tuple, 0), _word(tuple, 1), r, ext, strides, False)
        else:
            out += " count=" + String(integer) + " cols=" + _number(number)
            if tuple != 0:
                var s = Float64(0.0)
                for k in range(integer):  # small-loop(the numbers of one value)
                    s += _f64(tuple, k)
                out += " sum=" + _number(s)
    elif kind == H_VALUE_INTEGERS or kind == H_VALUE_DATETIMES:
        out += " count=" + String(integer)
        if tuple != 0 and (flags & H_VALUE_STRIDED) != 0:
            # lane w560-array-params: a described integer array's own element type and SHAPE (any rank), as the
            # record shows a described ARRAY's, so a forms case sees a 3-D or an int32 array arrive as it was held
            var ext = List[Int](length=8, fill=0)
            var strides = List[Int](length=8, fill=0)
            var r = _strided_parts(tuple, ext, strides)
            out += " strided=1 dtype=" + _dtype_word_name(_word(tuple, 1)) + _shape_text(r, ext)
            out += _summary(_word(tuple, 0), _word(tuple, 1), r, ext, strides, False)
        if tuple != 0 and (flags & H_VALUE_STRIDED) == 0:
            out += " items="
            for k in range(integer):  # small-loop(the integers of one value)
                if k > 0:
                    out += ","
                out += String(_word(tuple, k))
    elif kind == H_VALUE_TEXTS and (flags & H_VALUE_STRIDED) != 0 and tuple != 0:
        # lane w712: a list of texts described with its byte count
        out += " count=" + String(_word(tuple, 6)) + " bytes=" + String(_word(tuple, 5))
        out += _texts(_word(tuple, 0), _word(tuple, 6))
    elif kind == H_VALUE_TEXTS:
        out += " count=" + String(integer)
        if text != 0:
            out += _texts(text, integer)
    elif kind == H_VALUE_TEXT_COLUMN:
        # lane w663 (task L2): a TEXT COLUMN, offsets + bytes (texts[i] the bytes, tuples[i] the offsets, numbers[i]
        # their width): recorded as the values it holds, the same ' texts=a|b|..' a TEXTS value shows, so a forms case
        # reads what the adapter laid out whichever kind carried it
        out += " count=" + String(integer)
        # lane w711: a column given by its values' byte lengths, or as fixed-width cells, is laid out by the core's own
        # bodies and recorded by the form it came in, never a width of offsets it does not have
        var laid = List[Int64]()
        if Int(number) == H_TEXT_COLUMN_LENGTHS or Int(number) == H_TEXT_COLUMN_FIXED:
            var by_length = Int(number) == H_TEXT_COLUMN_LENGTHS
            try:
                if by_length:
                    text_column_lengths(tuple, integer, laid, key)
                else:
                    text_fixed_column(text_fixed_open(tuple, key), laid, key)
                var offsets = Int(laid.unsafe_ptr())
                out += _column_texts(text if by_length else offsets + 8 * (integer + 1), offsets, 8, integer)
            except refusal:
                out += " refused=" + String(refusal)
            _ = len(laid)  # read through its address above
            out += " form=lengths" if by_length else " form=cells"
        else:
            if integer > 0 and text != 0 and tuple != 0:
                out += _column_texts(text, tuple, Int(number), integer)
            out += " width=" + _number(number)
    elif kind == H_VALUE_BYTES:
        out += " count=" + String(integer) + " lengths="
        if handle != 0:
            var at = 0
            for k in range(integer):  # small-loop(the byte strings of one value)
                if k > 0:
                    out += ","
                out += String(_word(handle, k))
            out += " bytes="
            for k in range(integer):  # small-loop(the byte strings of one value)
                if k > 0:
                    out += "|"
                if text != 0:
                    out += _esc_at(text + at, _word(handle, k))
                at += _word(handle, k)
    elif kind == H_VALUE_DICT:
        out += " count=" + String(integer)
        if text != 0:
            out += " keys=" + _esc_at(text, _c_len(text))
        out += _dict_map(integer, text, tuple)
    elif kind == H_VALUE_TREE:
        out += " count=" + String(integer)
        if handle != 0:
            out += _tree(integer, handle, tuple, text)
    else:
        out += " count=" + String(integer)
        if (flags & H_VALUE_STRIDED) != 0 and tuple != 0:
            # lane w712: a list of estimators' names, described with their byte count
            out += " bytes=" + String(_word(tuple, 5)) + _texts(_word(tuple, 0), _word(tuple, 6))
    return out + "\n"


def _find_key(n: Int, keys: Int, key: String) -> Int:
    """The index of the named value `key` of a call, or -1."""
    if keys == 0:
        return -1
    for i in range(n):  # small-loop(the values of one call)
        if _word(keys, i) != 0 and _c_text(_word(keys, i)) == key:
            return i
    return -1


def _truthy(i: Int, numbers: Int, integers: Int) -> Bool:
    if i < 0:
        return False
    return (numbers != 0 and _f64(numbers, i) != 0.0) or (integers != 0 and _word(integers, i) != 0)


def _refusing(n: Int, kinds: Int, texts: Int) raises -> Int:
    """The index of the first value that asks for a refusal (a TEXT value of the canned word "refuse_value"), or -1."""
    if kinds == 0 or texts == 0:
        return -1
    var word = _words("refuse_value")
    for i in range(n):  # small-loop(the values of one call)
        if (_word(kinds, i) & ~_KIND_FLAGS) == H_VALUE_TEXT and _word(texts, i) != 0:
            if _c_text(_word(texts, i)) == word:
                return i
    return -1


def _x_missing(x: Int, rows: Int, cols: Int, x_dtype: Int) raises -> Bool:
    """`_array_missing` of X, a table of numbers read as the matrix its columns spell, by the core's own body
    (core/table_matrix.mojo); any other table is not scanned."""
    if x == 0 or (x_dtype & H_X_TABLE) == 0:
        return _array_missing(x, rows, cols, x_dtype)
    var words = List[Int64]()
    var cells = List[UInt64]()
    var missing = table_matrix(x, False, words, cells) and _array_missing(Int(words.unsafe_ptr()), rows, cols,
                                                                          H_LAYOUT_STRIDED)
    _ = len(words)
    _ = len(cells)
    return missing


def _is_number_table(x: Int, x_dtype: Int) raises -> Bool:
    """Whether X is a table of numbers, which the core reads as a dense matrix (its words read, nothing copied)."""
    var words = List[Int64]()
    var cells = List[UInt64]()
    return (x_dtype & H_X_TABLE) != 0 and table_matrix(x, True, words, cells)


def _array_missing(x: Int, rows: Int, cols: Int, x_dtype: Int) -> Bool:
    """Whether X holds a missing value as the core reads it: a NaN of a float X (dense or strided), or R's NA (INT32_MIN)
    of an int32 / bool32 X lent with MOJOLEARN_STRIDED_INT_NA. A sparse or device X is not scanned."""
    if x == 0:
        return False
    var ext = List[Int](length=8, fill=0)
    var strides = List[Int]()
    var data = x
    var dtype = x_dtype & 255
    var rank = 2
    var column_major = False
    var int_na = False
    if (x_dtype & H_LAYOUT_STRIDED) != 0:
        var flags = _word(x, 4)
        if (flags & (H_STRIDED_IMAG_PLANE | H_STRIDED_SWAP)) != 0:
            return False
        strides = List[Int](length=8, fill=0)
        rank = _strided_parts(x, ext, strides)
        data = _word(x, 0)
        dtype = _word(x, 1)
        int_na = (flags & H_STRIDED_INT_NA) != 0
    elif (x_dtype & (H_LAYOUT_SPARSE | H_X_TABLE | H_LAYOUT_DEVICE)) != 0:
        return False
    else:
        ext[0] = rows
        ext[1] = cols
        column_major = (x_dtype & H_LAYOUT_COLUMN_MAJOR) != 0
    var is_float = dtype == H_DTYPE_F32 or dtype == H_DTYPE_F64
    var is_na_int = int_na and (dtype == H_DTYPE_I32 or dtype == H_DTYPE_BOOL32)
    var item = _item(dtype)
    if data == 0 or item == 0 or not (is_float or is_na_int):
        return False
    var coord = List[Int](length=8, fill=0)
    for i in range(_count(ext, rank)):  # small-loop(the elements of one fit's X: a handful)
        _coords(i, ext, rank, coord)
        var p = data + _offset(coord, ext, strides, rank, column_major, item)
        if is_na_int:
            if MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=p)[] == Int32(-2147483648):
                return True
        else:
            var v = _elem_value(p, dtype)
            if v != v:
                return True
    return False


# ---- fields and canned values


def _text_field(var name: String, value: String) -> ResultArray:
    """A rank-0 TEXT field of one value."""
    var bytes = List[UInt8](capacity=value.byte_length() + 1)
    var src = value.as_bytes()
    for b in range(len(src)):  # small-loop(the bytes of one value)
        bytes.append(src[b])
    bytes.append(UInt8(0))
    return ResultArray(name^, RESULT_DTYPE_TEXT, 0, 1, 0, bytes^)


def _scalar_field(var name: String, dtype: Int, var data: List[UInt8]) -> ResultArray:
    return ResultArray(name^, dtype, 0, 1, 0, data^)


def _i64_bytes(v: Int) -> List[UInt8]:
    var data = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = Int64(v)
    return data^


def _f64_bytes(v: Float64) -> List[UInt8]:
    var data = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = v
    return data^


def _write_counting(dst: Int, dtype: Int, rows: Int, cols: Int, column_major: Bool) raises:
    """The canned values 1, 2, .. (row-major) into `dst` as `dtype`, row- or column-major: the core's converter."""
    var n = rows * cols
    if n <= 0:
        return
    var src = List[Int64](capacity=n)
    for i in range(n):  # small-loop(the elements of one canned output: a handful)
        src.append(Int64(i + 1))
    member_convert(Int(src.unsafe_ptr()), MEMBER_I64, cols, dst, dtype, rows, cols, column_major)
    _ = len(src)  # read through its address above


def _counting_field(var name: String, dtype: Int, var shape: List[Int]) raises -> ResultArray:
    """A RESULT field of `shape` holding 1, 2, .. in `dtype` (a complex dtype: (k, 0) pairs; a dtype the converter
    does not write, or with no element bytes: float64)."""
    var count = 1
    for a in range(len(shape)):  # small-loop(the field's axes)
        count *= shape[a]
    if dtype == H_DTYPE_C64 or dtype == H_DTYPE_C128:
        var part = H_DTYPE_F32 if dtype == H_DTYPE_C64 else H_DTYPE_F64
        var src = List[Int64](capacity=2 * count)
        for i in range(count):  # small-loop(the elements of one canned field)
            src.append(Int64(i + 1))
            src.append(Int64(0))
        var data = List[UInt8](length=2 * count * _item(part), fill=UInt8(0))
        if count > 0:
            member_convert(Int(src.unsafe_ptr()), MEMBER_I64, 2 * count, Int(data.unsafe_ptr()), part, 1, 2 * count,
                           False)
        _ = len(src)
        return result_shaped(name^, dtype, shape, data^)
    var dt = dtype if _item(dtype) > 0 and dtype != H_DTYPE_TEXT else H_DTYPE_F64
    var data = List[UInt8](length=count * _item(dt), fill=UInt8(0))
    try:
        _write_counting(Int(data.unsafe_ptr()), dt, count, 1, False)
    except:
        dt = H_DTYPE_F64
        data = List[UInt8](length=count * 8, fill=UInt8(0))
        _write_counting(Int(data.unsafe_ptr()), dt, count, 1, False)
    return result_shaped(name^, dt, shape, data^)


def _mint(function: Int, var fields: List[ResultArray], result: Int) raises:
    if result != 0 and len(fields) > 0:
        _put(result, result_mint(function, fields^))


# ---- states


def _state_live(slot: _SlotPtr, h: Int) -> Int:
    """The slot of live state `h`, or -1 (a RESULT handle, a freed one or one this library never made)."""
    if h <= 0 or (h & _RESULT_TAG) != 0:
        return -1
    var s = (h & 0xFFFFFFFF) - 1
    var gen = (h >> 32) & 0x3FFFFFFF
    if s < 0 or s >= _STATES or not slot[].states[s].live or slot[].states[s].gen != gen:
        return -1
    return s


def _live(h: Int) raises -> Bool:
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = _state_live(slot, h)
    shared_slot_unlock(word)
    return s >= 0


def _state_class(h: Int) raises -> String:
    """The class of live state `h`; refused (raised) in the C library's words when it is not live."""
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = _state_live(slot, h)
    var cls = slot[].states[s].cls.copy() if s >= 0 else String("")
    shared_slot_unlock(word)
    if s < 0:
        raise Error("ValueError: mojolearn core C API: state " + String(h) + " is not a live state of this library")
    return cls^


def _dead_state(h: Int) -> Int:
    return _fail(CAPI_REFUSED, "ValueError: mojolearn core C API: state " + String(h)
        + " is not a live state of this library")


def _state_new(cls: String, high: Bool) raises -> Int:
    """A new state's handle, (generation << 32) | (slot + 1), above 2^32; `high`: a generation of at least 2^22, so the
    handle is above 2^54 and no float64 holds it (its slot word is never a multiple of 4: above 2^54 a double's step
    is 4). 0 when the table is full."""
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var handle = 0
    for s in range(_STATES):  # small-loop(the state slots, once per construction)
        if high and ((s + 1) & 3) == 0:
            continue
        if not slot[].states[s].live:
            var gen = (slot[].states[s].gen + 1) & 0x3FFFFFFF
            if gen == 0:
                gen = 1
            if high:
                gen = gen | _HIGH_GENERATION
            else:
                gen = gen & ~_HIGH_GENERATION
                if gen == 0:
                    gen = 1
            slot[].states[s].gen = gen
            slot[].states[s].live = True
            slot[].states[s].cls = cls.copy()
            slot[].states[s].clear_values()
            slot[].states[s].fitted = False
            slot[].states[s].features = 0
            slot[].states[s].outputs = 0
            handle = (gen << 32) | (s + 1)
            break
    shared_slot_unlock(word)
    return handle


def _store_values(h: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int) raises:
    """The values of a call kept on state `h` by key (a text only for a TEXT value)."""
    var given = List[String]()
    for i in range(n):  # small-loop(the values of one call)
        given.append(_c_text(_word(texts, i)) if texts != 0 and _word(texts, i) != 0 else String(""))
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = _state_live(slot, h)
    if s >= 0:
        for i in range(n):  # small-loop(the values of one call)
            if keys == 0 or _word(keys, i) == 0:
                continue
            var kind = _word(kinds, i) & ~_KIND_FLAGS
            var number = _f64(numbers, i) if numbers != 0 else Float64(0.0)
            var integer = _word(integers, i) if integers != 0 else Int(number)
            var has_text = kind == H_VALUE_TEXT and texts != 0 and _word(texts, i) != 0
            slot[].states[s].set_value(_c_text(_word(keys, i)), kind, number, integer, given[i], has_text)
    shared_slot_unlock(word)


def _construct(what: String, name: Int, cls_in: String, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
               texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
               shapes: Int, array_dtypes: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, family: Int,
               state: Int) -> Int:
    """A construction of any class name: recorded ("construct <name>", the array block, x, the values), refused when a
    TEXT value is the canned "refuse" (no state made), else a state holding the values."""
    if name == 0 and cls_in.byte_length() == 0:
        return _fail(CAPI_REFUSED, "TypeError: " + what + ": the estimator name must not be NULL")
    if family == 0 or state == 0:
        return _fail(CAPI_ARGUMENTS, what + ": family and state must not be NULL")
    if n > 0 and (keys == 0 or kinds == 0):
        return _fail(CAPI_ARGUMENTS, what + ": keys and kinds must not be NULL")
    if n_arrays > 0 and (arrays == 0 or ranks == 0 or array_dtypes == 0):
        return _fail(CAPI_ARGUMENTS, what + ": arrays, ranks and array_dtypes must not be NULL with n_arrays "
            + String(n_arrays))
    try:
        var cls = cls_in.copy() if cls_in.byte_length() > 0 else _c_text(name)
        var record = "construct " + cls + "\n"
        for i in range(n_arrays):  # small-loop(the arrays of one construction's block)
            var key = _c_text(_word(array_keys, i)) if array_keys != 0 and _word(array_keys, i) != 0 else String("")
            var rank = _word(ranks, i)
            var shape = _word(shapes, i) if shapes != 0 else 0
            record += _describe_array(key, _word(arrays, i), rank, _extents(shape, rank), _word(array_dtypes, i))
        if x != 0:
            var ext = List[Int](length=8, fill=0)
            ext[0] = rows
            ext[1] = cols
            record += _describe_array(String("x"), x, 2 if cols > 0 else 1, ext, x_dtype)
        for i in range(n):  # small-loop(the values of one construction)
            record += _describe_value(i, keys, kinds, numbers, integers, texts, tuples, handles)
        _keep(_LAST, record)
        _keep(_MEMBER, record)  # (stub.last: a language without stub_last_call reads it there)
        var bad = _refusing(n, kinds, texts)
        if bad >= 0:
            return _fail(CAPI_REFUSED, _words("construct_refused").replace("{class}", cls).replace(
                "{key}", _c_text(_word(keys, bad))))
        var handle = _state_new(cls, False)
        if handle == 0:
            return _fail(CAPI_REFUSED, _words("state_table_full"))
        _store_values(handle, n, keys, kinds, numbers, integers, texts)
        _put(family, 0)
        _put(state, handle)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


# ---- info


# (the export shells, `@export def mojolearn_<name>(...) abi("C") -> Int`, are written by tools/ops/gen_stand_in.py from
# the header: a `_raising_mojolearn_<name>` body below gets the shell that keeps a raised text as the refusal; the
# shells that are only a call or a word are named in shells.json)


def _raising_mojolearn_core_version(buf: Int, cap: Int, length: Int) raises -> Int:
    return _text_out("mojolearn_core_version", _words("version"), buf, cap, length)


def _raising_mojolearn_text_values(src: Int, name: Int, dst: Int, dst_bytes: Int, length: Int) raises -> Int:
    """Fixed-width texts as TEXT elements by the core's own body (lane w711): what an adapter does before most calls that
    take a text array, so the stand-in answers it as the library does."""
    var what = _c_text(name) if name != 0 else String("the text array")
    var written = text_fixed_values(text_fixed_open(src, what), dst, dst_bytes, what)
    _put_if(length, written)
    return CAPI_OK


def _raising_mojolearn_array_nested(depth: Int, counts: Int, widths: Int, values: Int, count: Int, dtype: Int,
                                    target: Int, dst: Int, dst_bytes: Int, shape: Int) raises -> Int:
    """A nested list as one array by the core's own body (lane w711): Python's Array.from_list."""
    array_nested(depth, counts, widths, values, count, dtype, target, dst, dst_bytes, shape)
    return CAPI_OK


def _raising_mojolearn_core_citation(buf: Int, cap: Int, length: Int) raises -> Int:
    return _text_out("mojolearn_core_citation", _words("citation"), buf, cap, length)


@export
def mojolearn_core_column(device: Int, vendor: Int, mode: Int) abi("C") -> Int:
    _put_if(device, H_DEVICE_CPU)
    _put_if(vendor, H_VENDOR_CPU)
    _put_if(mode, H_MODE_IDENTICAL)
    return CAPI_OK


@export
def mojolearn_member_route_check(family: Int, device: Int, mode: Int) abi("C") -> Int:
    if device == H_DEVICE_GPU:
        try:
            return _fail(CAPI_REFUSED, _words("gpu_refused"))
        except error:
            return _fail(CAPI_REFUSED, String(error))
    return CAPI_OK


@export
def mojolearn_estimator_describe(name: Int, family: Int, kind: Int, n_params: Int) abi("C") -> Int:
    """Any class name: the stand-in's one family, kind 0, no described parameters."""
    if name == 0:
        return _fail(CAPI_REFUSED, "TypeError: mojolearn_estimator_describe: the estimator name must not be NULL")
    _put_if(family, 0)
    _put_if(kind, 0)
    _put_if(n_params, 0)
    return CAPI_OK


def _raising_mojolearn_core_last_error_result(result: Int) raises -> Int:
    """The calling thread's last refusal as a RESULT, by the core's one rule (core/refusal_result.mojo)."""
    if result == 0:
        return CAPI_ARGUMENTS  # (no text stored: the thread's refusal stays the one asked about)
    _put(result, 0)
    var length = last_error_get(0, 0)
    if length <= 0:
        return CAPI_OK
    var buf = List[UInt8](length=length + 1, fill=UInt8(0))
    _ = last_error_get(Int(buf.unsafe_ptr()), length + 1)
    var text = _c_text(Int(buf.unsafe_ptr()))
    _ = len(buf)  # read through its address above (AGENTS.md part 6)
    _put(result, result_mint(-1, refusal_result_fields(text)))
    return CAPI_OK


def _raising_mojolearn_notice_details(text: Int, operation: Int, result: Int) raises -> Int:
    """A warning's identity, by the core's one rule (core/refusal_result.mojo)."""
    if text == 0 or result == 0:
        return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn_notice_details: text and result must not be NULL")
    _put(result, result_mint(-1, notice_result_fields(
        _c_text(text), _c_text(operation) if operation != 0 else String(""))))
    return CAPI_OK


# ---- the records a test reads by name (not header functions)


@export
def stub_last_call(buf: Int, cap: Int, length: Int) abi("C") -> Int:
    """The record of the last call the stand-in took (the text buffer protocol); "" before any."""
    try:
        return _text_out("stub_last_call", _kept(_LAST), buf, cap, length)
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def stub_live_states() abi("C") -> Int:
    try:
        var slot = _stand_in()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var count = 0
        for s in range(_STATES):  # small-loop(the state slots)
            if slot[].states[s].live:
                count += 1
        shared_slot_unlock(word)
        return count
    except:
        return -1


@export
def stub_double_frees() abi("C") -> Int:
    try:
        var slot = _stand_in()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var count = slot[].double_frees
        shared_slot_unlock(word)
        return count
    except:
        return -1


# ---- states and their values


@export
def mojolearn_estimator_new_named(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                                  tuples: Int, family: Int, state: Int) abi("C") -> Int:
    return _construct(String("mojolearn_estimator_new_named"), name, String(""), n, keys, kinds, numbers, integers,
                      texts, tuples, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, family, state)


@export
def mojolearn_estimator_new_with_handles(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
                                         texts: Int, tuples: Int, handles: Int, family: Int, state: Int) abi("C") -> Int:
    return _construct(String("mojolearn_estimator_new_with_handles"), name, String(""), n, keys, kinds, numbers,
                      integers, texts, tuples, handles, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, family, state)


@export
def mojolearn_estimator_new_with_block(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
                                       texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int,
                                       arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int, x: Int, rows: Int,
                                       cols: Int, x_dtype: Int, family: Int, state: Int) abi("C") -> Int:
    """THE ONE-CALL CONSTRUCTION: as _new_with_handles, its array block and x recorded too (nothing delivered)."""
    return _construct(String("mojolearn_estimator_new_with_block"), name, String(""), n, keys, kinds, numbers,
                      integers, texts, tuples, handles, n_arrays, array_keys, arrays, ranks, shapes, array_dtypes, x,
                      rows, cols, x_dtype, family, state)


@export
def mojolearn_estimator_new_framework(framework: Int, model: Int, mode: Int, n: Int, keys: Int, kinds: Int,
                                      numbers: Int, integers: Int, texts: Int, tuples: Int, handles: Int, family: Int,
                                      state: Int) abi("C") -> Int:
    """A state from another framework's description: translates nothing; records "framework <f> model=<m> mode=<mode>"
    and the values as they arrived (stub.made) and makes a canned state of the canned regression or other class."""
    try:
        var record = "framework " + _c_text(framework) + " model=" + _c_text(model) + " mode=" + _c_text(mode) + "\n"
        if n > 0 and kinds != 0 and keys != 0:
            for i in range(n):  # small-loop(the values of one construction)
                record += _describe_value(i, keys, kinds, numbers, integers, texts, tuples, handles)
        _keep(_MADE, record)
        var cls = _words("framework_regression_class") if (mode != 0 and _c_text(mode) == _words(
            "framework_regression_mode")) else _words("framework_other_class")
        return _construct(String("mojolearn_estimator_new_framework"), 0, cls, n, keys, kinds, numbers, integers, texts,
                          tuples, handles, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, family, state)
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_member_free(family: Int, state: Int) abi("C") -> Int:
    """A handle freed twice, or one this library never made, is answered 0 as the core answers it, and COUNTED."""
    if state == 0:
        return CAPI_OK
    try:
        var slot = _stand_in()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var s = _state_live(slot, state)
        if s >= 0:
            slot[].states[s].live = False
            slot[].states[s].clear_values()
        else:
            slot[].double_frees += 1
        shared_slot_unlock(word)
    except:
        pass
    return CAPI_OK


def _raising_mojolearn_member_held(state: Int, held: Int) raises -> Int:
    if held == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_member_held: held must not be NULL")
    _put(held, 1 if _live(state) else 0)
    return CAPI_OK


def _raising_mojolearn_member_capabilities(family: Int, state: Int, mask: Int, devices: Int, modes: Int) raises -> Int:
    if mask == 0 and devices == 0 and modes == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_member_capabilities: mask, devices and modes must not all be NULL")
    if state != 0 and not _live(state):
        return _dead_state(state)
    _put_if(mask, 0)
    _put_if(devices, 1 << H_DEVICE_CPU)
    _put_if(modes, (1 << H_MODE_IDENTICAL) | (1 << H_MODE_FAST))
    return CAPI_OK


def _raising_mojolearn_member_used(family: Int, state: Int, device: Int, vendor: Int, mode: Int) raises -> Int:
    if not _live(state):
        return _dead_state(state)
    return mojolearn_core_column(device, vendor, mode)


def _raising_mojolearn_member_shape(family: Int, state: Int, features: Int, outputs: Int, classes: Int) raises -> Int:
    """A fitted state's shape: the last fit's X columns, y's columns (1 for a vector), no classes; an unfitted state
    refused in the canned NotFittedError words. A canned form: nothing is learned."""
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = _state_live(slot, state)
    var fitted = s >= 0 and slot[].states[s].fitted
    var f = slot[].states[s].features if s >= 0 else 0
    var o = slot[].states[s].outputs if s >= 0 else 0
    var cls = slot[].states[s].cls.copy() if s >= 0 else String("")
    shared_slot_unlock(word)
    if s < 0:
        return _dead_state(state)
    if not fitted:
        return _fail(CAPI_REFUSED, _words("not_fitted").replace("{class}", cls))
    _put_if(features, f)
    _put_if(outputs, o)
    _put_if(classes, 0)
    return CAPI_OK


def _raising_mojolearn_estimator_class(state: Int, buf: Int, cap: Int, length: Int) raises -> Int:
    return _text_out("mojolearn_estimator_class", _state_class(state), buf, cap, length)


def _raising_mojolearn_estimator_index_base(state: Int, base: Int) raises -> Int:
    """A live state's index base, 0 or 1 (the stand-in writes no positions, so it keeps nothing)."""
    if not _live(state):
        return _dead_state(state)
    if base != 0 and base != 1:
        return _fail(CAPI_REFUSED, "ValueError: mojolearn_estimator_index_base: base must be 0 or 1, got " + String(base))
    return CAPI_OK


def _raising_mojolearn_estimator_closed_text(estimator: Int, buf: Int, cap: Int, length: Int) raises -> Int:
    var text = _words("closed").replace("{class}", _c_text(estimator) if estimator != 0 else String("estimator"))
    if buf == 0 and cap == -1:
        _put_if(length, text.byte_length())
        return _fail(CAPI_REFUSED, text^)
    return _text_out("mojolearn_estimator_closed_text", text, buf, cap, length)


def _raising_mojolearn_estimator_notice(family: Int, state: Int, index: Int, buf: Int, cap: Int, length: Int,
                                        category: Int, count: Int) raises -> Int:
    """The warnings a fit left: the stand-in fits nothing, so a state has none (index -1 answers *count 0)."""
    _put_if(count, 0)
    _put_if(length, 0)
    _put_if(category, 0)
    if index < 0:
        return CAPI_OK
    return _fail(CAPI_REFUSED, _words("no_warning").replace("{index}", String(index)))


# ---- fitted attributes: the canned fields of group "attributes" (canned.json), read by name; nothing is learned


def _attribute_canned(state: Int, attribute: Int) raises -> _Canned:
    """The canned field named `attribute` of the group "attributes" for live state `state`. Raised: a state that is
    not live in the C library's words, an unfitted one in the canned NotFittedError words, a name the group does not
    hold in the canned "no_attribute" words."""
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = _state_live(slot, state)
    var fitted = s >= 0 and slot[].states[s].fitted
    var cls = slot[].states[s].cls.copy() if s >= 0 else String("")
    shared_slot_unlock(word)
    if s < 0:
        raise Error("ValueError: mojolearn core C API: state " + String(state) + " is not a live state of this library")
    if not fitted:
        raise Error(_words("not_fitted").replace("{class}", cls))
    var name = _c_text(attribute)
    # (the tables are read only once filled: no lock, as `_group`)
    for g in range(len(slot[].table.group_names)):  # small-loop(the canned groups: a couple of dozen)
        if slot[].table.group_names[g] == "attributes":
            for k in range(len(slot[].table.groups[g])):  # small-loop(the canned attributes: a dozen)
                if slot[].table.groups[g][k].name == name:
                    return slot[].table.groups[g][k].copy()
    raise Error(_words("no_attribute").replace("{class}", cls).replace("{name}", name))


def _result_attribute(state: Int, name: String) raises -> Int:
    """The canned group of a RESULT ATTRIBUTE (an attribute the core answers as a RESULT, a container's items:
    fit_loop_'s tuple, MCMC.last_state's named arrays): the index of group "attribute:<name>" (canned.json), or -1 for
    an attribute read plainly. Asked of a live, fitted state only, refused as `_attribute_canned` refuses (the same
    words)."""
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = _state_live(slot, state)
    var fitted = s >= 0 and slot[].states[s].fitted
    var cls = slot[].states[s].cls.copy() if s >= 0 else String("")
    shared_slot_unlock(word)
    var key = String("attribute:") + name
    var at = -1
    # (the tables are read only once filled: no lock, as `_group`)
    for g in range(len(slot[].table.group_names)):  # small-loop(the canned groups: a couple of dozen)
        if slot[].table.group_names[g] == key:
            at = g
    if at < 0:
        return -1
    if s < 0:
        raise Error("ValueError: mojolearn core C API: state " + String(state) + " is not a live state of this library")
    if not fitted:
        raise Error(_words("not_fitted").replace("{class}", cls))
    return at


def _raising_mojolearn_estimator_result(state: Int, name: Int, result: Int) raises -> Int:
    """A RESULT ATTRIBUTE's answer (mojolearn_estimator_result): the canned group "attribute:<name>" whole, as the core
    writes a container's items (core/member_container_result.mojo: a tuple's fields "0" .. "n-1" under the nesting
    root "", a named container's fields by their keys); a name with no such group refused in the canned "no_attribute"
    words. Nothing is computed."""
    _put_if(result, 0)
    if name == 0 or result == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_result: name and result must not be NULL")
    var text = _c_text(name)
    if _result_attribute(state, text) < 0:
        raise Error(_words("no_attribute").replace("{class}", _state_class(state)).replace("{name}", text))
    var fields = _group(String("attribute:") + text)
    _state_fields(fields)
    _put(result, result_mint(-1, fields^))
    return CAPI_OK


def _state_fields(mut fields: List[ResultArray]) raises:
    """A group of NAMED STATES ("@handles" among its fields, the first field its handles): each handle a NEW fitted
    state of the canned class "keyed_state_class", the caller's to free, as the core's present makes them. Any other
    group is left as it is."""
    var named = False
    for f in range(len(fields)):  # small-loop(the fields of one canned group)
        named = named or fields[f].name == "@handles"
    if not named:
        return
    var cls = _words("keyed_state_class")
    var made = List[UInt8]()
    var slot = _stand_in()
    var word = _lock_word(slot)
    for _ in range(fields[0].rows):  # small-loop(the canned states: two)
        var handle = _state_new(cls, False)
        if handle == 0:
            raise Error(_words("state_table_full"))
        shared_slot_lock(word)
        var s = _state_live(slot, handle)
        if s >= 0:
            slot[].states[s].fitted = True
        shared_slot_unlock(word)
        made.extend(_i64_bytes(handle))
    fields[0].data = made^


def _raising_mojolearn_estimator_present(state: Int, name: Int, result: Int) raises -> Int:
    """AN ATTRIBUTE'S WHOLE ANSWER (mojolearn_estimator_present), for the attributes canned as a RESULT: the group
    "attribute:<name>", as `_raising_mojolearn_estimator_result` answers it (lane w712a: keyed states' forms, their
    handles, names and "@keys")."""
    return _raising_mojolearn_estimator_result(state, name, result)


def _raising_mojolearn_estimator_present_read(state: Int, name: Int, result: Int, form: Int, words: Int,
                                              n_fields: Int, names: Int, names_cap: Int) raises -> Int:
    if form == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_present_read: form must not be NULL")
    var rc = _raising_mojolearn_estimator_result(state, name, result)
    if rc != CAPI_OK:
        return rc
    return result_c_read(_word(result, 0), form, words, n_fields, names, names_cap)


def _raising_mojolearn_estimator_attribute_form(estimator: Int, state: Int, attribute: Int, form: Int) raises -> Int:
    """THE PRESENTED FORM of a canned attribute: form[0] its kind (a rank-0 field a scalar, a TEXT field texts, a NONE
    field none, else an array), form[1] its rank, form[2 .. 4] its extents (the unused 0), form[5] its stored dtype. A
    RESULT ATTRIBUTE (`_result_attribute`) is MOJOLEARN_PRESENT_RESULT, rank 0, no extents, dtype -1: the adapter reads
    it through mojolearn_estimator_result."""
    if estimator == 0 or attribute == 0 or form == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_attribute_form: estimator, attribute and form must not be NULL")
    if _result_attribute(state, _c_text(attribute)) >= 0:
        _put(form, H_PRESENT_RESULT)
        for j in range(4):  # small-loop(the rank and three extent words)
            _put(form + 8 * (1 + j), 0)
        _put(form + 40, -1)
        return CAPI_OK
    var c = _attribute_canned(state, attribute)
    var rank = len(c.shape)
    var kind = H_PRESENT_SCALAR if rank == 0 else H_PRESENT_ARRAY
    if c.dtype == H_DTYPE_TEXT:
        kind = H_PRESENT_TEXTS
    elif c.dtype == H_DTYPE_NONE:
        kind = H_PRESENT_NONE
    _put(form, kind)
    _put(form + 8, rank)
    for j in range(3):  # small-loop(three extent words)
        _put(form + 8 * (2 + j), c.shape[j] if j < rank else 0)
    _put(form + 40, c.dtype)
    return CAPI_OK


def _raising_mojolearn_estimator_attribute(estimator: Int, state: Int, attribute: Int, dst: Int, dst_bytes: Int,
                                           dst_dtype: Int, rows: Int, cols: Int, dtype: Int) raises -> Int:
    """READ a canned attribute: *rows x *cols its stored shape (a scalar 1 x 1, a vector 1 x n, a rank-2 or rank-3
    field its first extent x the rest, a TEXT field 1 x its bytes), *dtype its stored dtype; with dst != NULL copied
    into dst as stored (dst_dtype -1 or the stored dtype) or converted to dst_dtype by the core's converter."""
    if estimator == 0 or attribute == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_attribute: estimator and attribute must not be NULL")
    var c = _attribute_canned(state, attribute)
    var rank = len(c.shape)
    var r = 1
    var k = 1
    if c.dtype == H_DTYPE_NONE:
        r = 0  # Python's None: 0 x 0, as the library answers it (capi/mojolearn_core_capi.mojo)
        k = 0
    elif c.dtype == H_DTYPE_TEXT:
        k = len(c.data)
    elif rank == 1:
        k = c.shape[0]
    elif rank >= 2:
        r = c.shape[0]
        for a in range(1, rank):  # small-loop(the field's axes)
            k *= c.shape[a]
    _put_if(rows, r)
    _put_if(cols, k)
    _put_if(dtype, c.dtype)
    if dst == 0 or c.dtype == H_DTYPE_NONE:
        return CAPI_OK
    if dst_dtype < 0 or dst_dtype == c.dtype or c.dtype == H_DTYPE_TEXT:
        if dst_bytes < len(c.data):
            return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn_estimator_attribute: dst holds " + String(dst_bytes)
                + " bytes, the attribute needs " + String(len(c.data)))
        var dst_bytes_at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst)
        for b in range(len(c.data)):  # small-loop(the bytes of one canned attribute)
            dst_bytes_at[b] = c.data[b]
        return CAPI_OK
    if dst_bytes < r * k * _item(dst_dtype):
        return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn_estimator_attribute: dst holds " + String(dst_bytes)
            + " bytes, the attribute needs " + String(r * k * _item(dst_dtype)))
    member_convert(Int(c.data.unsafe_ptr()), c.dtype, k, dst, dst_dtype, r, k, False)
    _ = len(c.data)  # read through its address above
    return CAPI_OK


def _raising_mojolearn_estimator_set_attribute(estimator: Int, state: Int, attribute: Int, src: Int, rows: Int,
                                               cols: Int, dtype: Int) raises -> Int:
    """ASSIGN a fitted attribute: recorded ("set_attribute <name>" and the array line of `src`, a strided descriptor
    when `dtype` carries MOJOLEARN_LAYOUT_STRIDED), accepted for a name of the canned word "assignable" (the next read
    still answers the canned field: nothing is kept), refused in the canned "not_assignable" words for any other."""
    if estimator == 0 or attribute == 0 or src == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_set_attribute: estimator, attribute and src must not be NULL")
    var cls = _state_class(state)
    var name = _c_text(attribute)
    var ext = List[Int](length=8, fill=0)
    ext[0] = rows
    ext[1] = cols
    var record = "set_attribute " + name + "\n" + _describe_array(name, src, 2, ext, dtype)
    _keep(_LAST, record)
    var names = _words("assignable")
    for part in names.split(" "):  # small-loop(the canned assignable names: a few)
        if String(part) == name:
            return CAPI_OK
    return _fail(CAPI_REFUSED, _words("not_assignable").replace("{class}", cls).replace("{name}", name))


@export
def mojolearn_estimator_clone(state: Int, family: Int, clone: Int) abi("C") -> Int:
    if family == 0 or clone == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_clone: family and clone must not be NULL")
    try:
        var slot = _stand_in()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var s = _state_live(slot, state)
        var copy = slot[].states[s].copy() if s >= 0 else _State()
        shared_slot_unlock(word)
        if s < 0:
            return _dead_state(state)
        var handle = _state_new(copy.cls, False)
        if handle == 0:
            return _fail(CAPI_REFUSED, _words("state_table_full"))
        shared_slot_lock(word)
        var t = _state_live(slot, handle)
        if t >= 0:
            for i in range(len(copy.keys)):  # small-loop(the values one state holds)
                slot[].states[t].set_value(copy.keys[i], copy.kinds[i], copy.numbers[i], copy.integers[i],
                                           copy.texts[i], copy.has_text[i])
        shared_slot_unlock(word)
        _put(family, 0)
        _put(clone, handle)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_estimator_set_params(state: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                                   tuples: Int, handles: Int) abi("C") -> Int:
    """Recorded ("set_params", the values); a TEXT value "refuse" refused BEFORE any value is taken (the state is left
    as it was: the header's set_params rule)."""
    if n > 0 and (keys == 0 or kinds == 0):
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_set_params: keys and kinds must not be NULL")
    try:
        var record = String("set_params\n")
        for i in range(n):  # small-loop(the values of one call)
            record += _describe_value(i, keys, kinds, numbers, integers, texts, tuples, handles)
        _keep(_LAST, record)
        var cls = _state_class(state)
        var bad = _refusing(n, kinds, texts)
        if bad >= 0:
            return _fail(CAPI_REFUSED, _words("set_params_refused").replace("{key}", _c_text(_word(keys, bad))).replace(
                "{class}", cls))
        _store_values(state, n, keys, kinds, numbers, integers, texts)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_estimator_get_param(state: Int, key: Int, kind: Int, number: Int, integer: Int, text_buf: Int,
                                  text_cap: Int, text_length: Int, handle: Int) abi("C") -> Int:
    if key == 0:
        return _fail(CAPI_REFUSED, "TypeError: mojolearn_estimator_get_param: key must not be NULL")
    try:
        var name = _c_text(key)
        var slot = _stand_in()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var s = _state_live(slot, state)
        var at = -1
        var cls = String("")
        if s >= 0:
            cls = slot[].states[s].cls.copy()
            for i in range(len(slot[].states[s].keys)):  # small-loop(the values one state holds)
                if slot[].states[s].keys[i] == name:
                    at = i
        var found_kind = slot[].states[s].kinds[at] if at >= 0 else 0
        var found_number = slot[].states[s].numbers[at] if at >= 0 else Float64(0.0)
        var found_integer = slot[].states[s].integers[at] if at >= 0 else 0
        var found_text = slot[].states[s].texts[at].copy() if at >= 0 else String("")
        var found_has_text = slot[].states[s].has_text[at] if at >= 0 else False
        shared_slot_unlock(word)
        if s < 0:
            return _dead_state(state)
        if at < 0:
            return _fail(CAPI_REFUSED, _words("not_a_parameter").replace("{key}", name).replace("{class}", cls))
        var held = _canned_matrix(found_kind)
        if held[0] > 0:
            found_number = Float64(held[1])
            found_integer = held[0] * held[1]
        if kind != 0:
            _put(kind, found_kind)
        if number != 0:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=number)[] = found_number
        _put_if(integer, found_integer)
        _put_if(handle, 0)
        if not found_has_text:
            found_text = String("")
        return _text_out("mojolearn_estimator_get_param", found_text, text_buf, text_cap, text_length)
    except error:
        return _fail(CAPI_REFUSED, String(error))


# A MATRIX VALUE READ BACK (lane w712a): a state keeps no elements, so a parameter given as an array is answered as the
# 2 x 3 doubles 1, 2, .. 6 (row-major) and one given as date-times as the 2 x 2 ticks 1, 2, 3, 4, each written in the
# order the call's flags ask: what a language makes of a matrix the core writes column by column is this test's to read.


def _canned_matrix(kind: Int) -> List[Int]:
    """[rows, columns] of the canned matrix a value of `kind` is read back as; [0, 0] for any other kind."""
    var extents = List[Int](length=2, fill=0)
    if kind == H_VALUE_ARRAY or kind == H_VALUE_DATETIMES:
        extents[0] = 2
        extents[1] = 3 if kind == H_VALUE_ARRAY else 2
    return extents^


def _matrix_param(state: Int, key: Int, entry: String) raises -> List[Int]:
    """`_canned_matrix` of parameter `key` of a live state, refused by the entry's name for a value of another kind."""
    var kind = List[Int64](length=1, fill=Int64(-1))
    var rc = mojolearn_estimator_get_param(state, key, Int(kind.unsafe_ptr()), 0, 0, 0, 0, 0, 0)
    var held = _canned_matrix(Int(kind[0]) if rc == CAPI_OK else -1)
    if held[0] == 0:
        raise Error(_words("unanswered").replace("{name}", entry))
    return held^


def _raising_mojolearn_estimator_get_param_shape(state: Int, key: Int, rank: Int, extents: Int,
                                                 container: Int) raises -> Int:
    var held = _matrix_param(state, key, "mojolearn_estimator_get_param_shape")
    _put_if(rank, 2)
    if extents != 0:
        _put(extents, held[0])
        _put(extents + 8, held[1])
    _put_if(container, 0)
    return CAPI_OK


def _raising_mojolearn_estimator_get_param_sizes(state: Int, key: Int, n_numbers: Int, n_integers: Int,
                                                 texts_length: Int) raises -> Int:
    var held = _matrix_param(state, key, "mojolearn_estimator_get_param_sizes")
    _put_if(n_numbers, held[0] * held[1])
    _put_if(n_integers, 0)
    _put_if(texts_length, 0)
    return CAPI_OK


def _raising_mojolearn_estimator_get_param_items(state: Int, key: Int, flags: Int, numbers: Int, numbers_cap: Int,
                                                 integers: Int, integers_cap: Int, texts_buf: Int, texts_cap: Int,
                                                 count: Int, texts_length: Int) raises -> Int:
    var held = _matrix_param(state, key, "mojolearn_estimator_get_param_items")
    var n = held[0] * held[1]
    if numbers != 0:
        if numbers_cap < n:
            return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_get_param_items: numbers holds too few elements")
        _write_counting(numbers, H_DTYPE_F64, held[0], held[1], flags == H_LAYOUT_COLUMN_MAJOR)
    _put_if(count, n)
    _put_if(texts_length, 0)
    return CAPI_OK


def _raising_mojolearn_estimator_get_param_times(state: Int, key: Int, unit: Int, unit_count: Int, flags: Int,
                                                 ticks: Int, ticks_cap: Int, count: Int) raises -> Int:
    var held = _matrix_param(state, key, "mojolearn_estimator_get_param_times")
    var n = held[0] * held[1]
    if ticks != 0:
        if ticks_cap < n:
            return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_get_param_times: ticks holds too few elements")
        _write_counting(ticks, H_DTYPE_I64, held[0], held[1], (flags & H_LAYOUT_COLUMN_MAJOR) != 0)
    _put_if(count, n)
    return CAPI_OK


@export
def mojolearn_estimator_param_names(state: Int, deep: Int, buf: Int, cap: Int, length: Int, count: Int) abi("C") -> Int:
    try:
        var slot = _stand_in()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var s = _state_live(slot, state)
        var names = String("")
        var n = 0
        if s >= 0:
            n = len(slot[].states[s].keys)
            for i in range(n):  # small-loop(the values one state holds)
                if i > 0:
                    names += chr(0)
                names += slot[].states[s].keys[i]
        shared_slot_unlock(word)
        if s < 0:
            return _dead_state(state)
        _put_if(count, n)
        return _text_out("mojolearn_estimator_param_names", names, buf, cap, length)
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_estimator_get_params(state: Int, deep: Int, result: Int) abi("C") -> Int:
    """get_params as the core writes it: one field per key (an int I64, a float F64, a bool BOOL, a text TEXT, None
    NONE) and "@form" FIELDS (a mapping, also of one key)."""
    if result == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_get_params: result must not be NULL")
    _put(result, 0)
    try:
        var fields = List[ResultArray]()
        var slot = _stand_in()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var s = _state_live(slot, state)
        if s >= 0:
            for i in range(len(slot[].states[s].keys)):  # small-loop(the values one state holds)
                var key = slot[].states[s].keys[i].copy()
                var kind = slot[].states[s].kinds[i]
                if kind == H_VALUE_INT:
                    fields.append(_scalar_field(key^, H_DTYPE_I64, _i64_bytes(slot[].states[s].integers[i])))
                elif kind == H_VALUE_BOOL:
                    var b = List[UInt8](length=1, fill=UInt8(1 if slot[].states[s].numbers[i] != 0.0 else 0))
                    fields.append(_scalar_field(key^, H_DTYPE_BOOL, b^))
                elif kind == H_VALUE_TEXT:
                    var shown = String("")
                    if slot[].states[s].has_text[i]:
                        shown = slot[].states[s].texts[i].copy()
                    fields.append(_text_field(key^, shown))
                elif kind == H_VALUE_NONE:
                    fields.append(ResultArray(key^, H_DTYPE_NONE, 0, 0, 0, List[UInt8]()))
                else:
                    fields.append(_scalar_field(key^, H_DTYPE_F64, _f64_bytes(slot[].states[s].numbers[i])))
        shared_slot_unlock(word)
        if s < 0:
            return _dead_state(state)
        fields.append(_scalar_field(String("@form"), H_DTYPE_I64, _i64_bytes(H_RESULT_FORM_FIELDS)))
        _put(result, result_mint(-1, fields^))
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_estimator_get_params_read(state: Int, deep: Int, result: Int, form: Int, words: Int, n_fields: Int,
                                        names: Int, names_cap: Int) abi("C") -> Int:
    if form == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_get_params_read: form must not be NULL")
    var rc = mojolearn_estimator_get_params(state, deep, result)
    if rc != CAPI_OK:
        return rc
    return result_c_read(_word(result, 0), form, words, n_fields, names, names_cap)


# ---- the methods every class answers (canned.json "methods")


def _method_of(slot: _SlotPtr, k: Int, cls: String) -> Bool:
    """Whether method `k` of the table is one class `cls` has (a method of no class: every class has it)."""
    var owner = slot[].table.methods[k].cls.byte_length()
    return owner == 0 or slot[].table.methods[k].cls == cls


def _method_count(slot: _SlotPtr, cls: String) -> Int:
    var count = 0
    for k in range(len(slot[].table.methods)):  # small-loop(the canned methods: a few dozen)
        if _method_of(slot, k, cls):
            count += 1
    return count


def _method_named(slot: _SlotPtr, cls: String, name: String, index: Int) -> Int:
    """The table row of class `cls`'s method `name` (or, with no name, its method number `index`), or -1."""
    var seen = 0
    for k in range(len(slot[].table.methods)):  # small-loop(the canned methods: a few dozen)
        if not _method_of(slot, k, cls):
            continue
        if (name.byte_length() > 0 and slot[].table.methods[k].name == name) or (name.byte_length() == 0
                                                                                  and index == seen):
            return k
        seen += 1
    return -1


def _method_for_call(slot: _SlotPtr, cls: String, op: Int, flags: Int) -> Int:
    """The method of class `cls` a member call of `op` is: with a query field in the call's flags, the method whose
    query + 1 it is (else the first with a query word, as before the class methods); without one, one without."""
    var query = flags & 0xFFFF
    var first = -1
    for k in range(len(slot[].table.methods)):  # small-loop(the canned methods: a few dozen)
        ref m = slot[].table.methods[k]
        if m.op != op or not _method_of(slot, k, cls) or ((m.query > 0) != (query != 0)):
            continue
        if query == 0 or m.query + 1 == query:
            return k
        if first < 0:
            first = k
    return first


@export
def mojolearn_estimator_method(estimator: Int, method: Int, index: Int, name_buf: Int, name_cap: Int, count: Int,
                               op: Int, fit_output: Int, inputs: Int, output: Int, output_dtype: Int, role: Int,
                               query: Int) abi("C") -> Int:
    try:
        var slot = _stand_in()
        var cls = _c_text(estimator) if estimator != 0 else String("")
        _put_if(count, _method_count(slot, cls))
        if method == 0 and index == -1:
            return CAPI_OK
        var name = _c_text(method) if method != 0 else String("")
        var k = _method_named(slot, cls, name, index)
        if k < 0:
            return _fail(CAPI_REFUSED, _words("no_method").replace("{name}", name.copy() if method != 0 else String("?")))
        ref m = slot[].table.methods[k]
        if name_buf != 0 and name_cap > m.name.byte_length():
            _ = _text_out("mojolearn_estimator_method", m.name, name_buf, name_cap, 0)
        _put_if(op, m.op)
        # a class's own fit method with a query word (fit_transform, canned.json): its fit output word is that query's
        # field, query + 1, which the fit's form and call then carry in their flags (`_method_for_call` finds the row by
        # it); every other method has none
        _put_if(fit_output, m.query + 1 if m.op == H_OP_FIT and m.query > 0 else 0)
        _put_if(inputs, m.inputs)
        _put_if(output, m.output)
        _put_if(output_dtype, -1)
        _put_if(role, 0)
        _put_if(query, m.query if m.query > 0 else -1)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_estimator_method_output(estimator: Int, method: Int, index: Int, name_buf: Int, cap: Int,
                                      n_outputs: Int, dtype: Int, rank: Int) abi("C") -> Int:
    try:
        var slot = _stand_in()
        var cls = _c_text(estimator) if estimator != 0 else String("")
        var name = _c_text(method) if method != 0 else String("")
        var k = _method_named(slot, cls, name, -1) if method != 0 else -1
        if k < 0:
            return _fail(CAPI_REFUSED, _words("no_method").replace("{name}", name.copy() if method != 0 else String("?")))
        ref m = slot[].table.methods[k]
        if len(m.outputs) > 0:
            ref mo = m.outputs[index if index >= 0 and index < len(m.outputs) else 0]
            if name_buf != 0 and cap > mo.name.byte_length():
                _ = _text_out("mojolearn_estimator_method_output", mo.name, name_buf, cap, 0)
            _put_if(n_outputs, len(m.outputs))
            _put_if(dtype, mo.dtype)
            _put_if(rank, mo.rank)
            return CAPI_OK
        if name_buf != 0 and cap > m.name.byte_length():
            _ = _text_out("mojolearn_estimator_method_output", m.name, name_buf, cap, 0)
        _put_if(n_outputs, 1)
        _put_if(dtype, H_DTYPE_F64 if m.output == H_OUTPUT_ROWS else -1)
        _put_if(rank, m.rank)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


def _width(m: _Method, cols: Int) -> Int:
    if m.width == "cols":
        return cols if cols > 0 else 1
    if m.width == "2":
        return 2
    return 1


# the kept word's fields, as the core packs them (src/capi/mojolearn_core_capi.mojo `_KEPT_DTYPE_SHIFT`,
# `_KEPT_RANK_SHIFT`, `_KEPT_FIELDS`): the presented dtype in bits 49 .. 56, the rank in 57 .. 58
comptime _KEPT_DTYPE_SHIFT = 49
comptime _KEPT_RANK_SHIFT = 57
comptime _KEPT_FIELDS = (1023 << _KEPT_DTYPE_SHIFT) | H_CALL_KEEP_FORM


def _plain_kept_op(op: Int) -> Bool:
    """The operations whose form the core lets a caller keep (src/capi/mojolearn_core_capi.mojo `_plain_kept_op`)."""
    return (op == H_OP_PREDICT or op == H_OP_PREDICT_PROBA or op == H_OP_DECISION or op == H_OP_TRANSFORM
            or op == H_OP_INVERSE_TRANSFORM or op == H_OP_PREDICT_STD or op == H_OP_SCORE_SAMPLES)


def _kept_word(rows: Int, width: Int, dtype: Int, rank: Int) -> Int:
    """The kept word of a dst form of `rows` x `width`, `dtype`, `rank`, by the core's rule (`_kept_form_word`): 0 when
    the form may not be kept (no rows, no width, a dtype outside 0 .. 255, a rank other than 1 or 2, a rank-1 form
    wider than one)."""
    if rows <= 0 or width <= 0 or dtype < 0 or dtype > 255 or (rank != 1 and rank != 2) or (rank == 1 and width != 1):
        return 0
    return H_CALL_CHECK_DST | H_CALL_KEEP_FORM | (dtype << _KEPT_DTYPE_SHIFT) | (rank << _KEPT_RANK_SHIFT)


@export
def mojolearn_member_call_form(family: Int, state: Int, op: Int, flags: Int, x: Int, rows: Int, cols: Int,
                               x_dtype: Int, y: Int, y_rows: Int, y_cols: Int, y_dtype: Int, n_keywords: Int,
                               form: Int) abi("C") -> Int:
    """THE FORM OF THE COMING CALL of a canned operation: rows by its width, at its rank, its dtype; DST (a dst per
    row) or RESULT (its outputs by name, the absent one marked). Any other operation refused in words."""
    if form == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_member_call_form: form must not be NULL")
    try:
        var slot = _stand_in()
        var k = _method_for_call(slot, _state_class(state), op, flags)  # (raised: a state that is not live)
        if k < 0 or slot[].table.methods[k].output != H_OUTPUT_ROWS:
            return _fail(CAPI_REFUSED, _words("no_canned_form").replace("{op}", String(op)).replace(
                "{flags}", String(flags)))
        ref m = slot[].table.methods[k]
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
        for w in range(H_X_FORM_WORDS):  # small-loop(the form's words)
            words[w] = Int64(0)
        var width = _width(m, cols)
        if m.call_form == H_CALL_FORM_RESULT:
            var n = rows if x != 0 else 0
            words[0] = Int64(n)
            words[1] = Int64(width)
            words[2] = Int64(m.call_dtype)
            words[3] = Int64(m.rank)
            words[4] = Int64(n)
            words[5] = Int64(width)
            words[7] = Int64(H_CALL_FORM_RESULT)
            return CAPI_OK
        var n = rows if x != 0 else y_rows
        words[0] = Int64(n)
        words[1] = Int64(width)
        words[2] = Int64(m.call_dtype)
        words[3] = Int64(m.rank)
        words[4] = Int64(n)
        words[5] = Int64(width if m.rank == 2 else 0)
        words[7] = Int64(H_CALL_FORM_DST)
        words[8] = Int64(m.rank)
        words[9] = Int64(n)
        words[10] = Int64(width if m.rank == 2 else 0)
        if (flags & H_CALL_KEEP_FORM) != 0 and (flags & H_QUERY_MASK) == 0 and _plain_kept_op(op):
            # a plain call's form may be kept (MOJOLEARN_CALL_KEEP_FORM): word 16 the negated kept word, the core's rule
            # (src/capi/mojolearn_core_capi.mojo `_kept_form_word`: a dst form of positive extents, rank 1 or 2; 0 none)
            words[16] = Int64(-_kept_word(n, width, m.call_dtype, m.rank))
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


def _raising_mojolearn_member_call_form_named(family: Int, state: Int, op: Int, flags: Int, x: Int, rows: Int,
                                              cols: Int, x_dtype: Int, y: Int, y_rows: Int, y_cols: Int, y_dtype: Int,
                                              n_keywords: Int, keywords: Int, kinds: Int, numbers: Int, integers: Int,
                                              tuples: Int, n_arrays: Int, form: Int) raises -> Int:
    """THE FORM OF THE COMING CALL, ASKED WITH ITS KEYWORDS: an X given as its columns (the named values "X.0", "X.1",
    ..) is sized as the core stacks it, float64 with as many columns as were named and a column's rows (its element
    count integers[i], over numbers[i] when it is a matrix); then the form mojolearn_member_call_form answers. A call
    given no column is answered exactly as mojolearn_member_call_form. No element is read."""
    var n_columns = 0
    var column_rows = 0
    for i in range(n_keywords):  # small-loop(the call's keywords)
        if keywords == 0 or _word(keywords, i) == 0:
            continue
        if _c_text(_word(keywords, i)).startswith("X."):
            if n_columns == 0 and integers != 0:
                var per = Int(_f64(numbers, i)) if numbers != 0 else 0
                column_rows = _word(integers, i) // per if per > 0 else _word(integers, i)
            n_columns += 1
    if n_columns == 0:
        return mojolearn_member_call_form(family, state, op, flags, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype,
                                          n_keywords, form)
    # (x 1: the columns stand for X, which the sizing call never reads; the columns are not keywords of the call)
    return mojolearn_member_call_form(family, state, op, flags, 1, column_rows, n_columns, H_DTYPE_F64, y, y_rows,
                                      y_cols, y_dtype, n_keywords - n_columns, form)


@export
def mojolearn_member_call_named(family: Int, state: Int, op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, y: Int,
                                y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int,
                                weights_dtype: Int, n_keywords: Int, keywords: Int, kinds: Int, numbers: Int,
                                integers: Int, texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int,
                                arrays: Int, ranks: Int, shapes: Int, array_dtypes: Int, n_dst: Int, dsts: Int,
                                dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int, flags: Int, value: Int,
                                result: Int) abi("C") -> Int:
    """THE FIT'S AND THE CANNED OPERATIONS' FORMS: records "member op=<op>", then X, y (a dense y of one column marked
    MOJOLEARN_LAYOUT_Y_MATRIX: rank 2, n x 1) and sample_weight as arrays, then the keywords, then the array block's
    arrays by their keys; fits nothing. A method's one dst is written 1, 2, ..; a fit marks the state fitted with its
    shape; a fit whose X holds a missing value is
    refused after the record; a RESULT method answers its canned group, an output left absent by its keyword marked 0
    in "@present"."""
    _put_if(result, 0)
    try:
        if not _live(state):
            return _dead_state(state)
        var cls = _state_class(state)
        if flags >= 0 and (flags & H_CALL_KEEP_FORM) != 0:
            # a call made with a KEPT form's word (MOJOLEARN_CALL_KEEP_FORM), refused as the core refuses it
            # (src/capi/mojolearn_core_capi.mojo mojolearn_member_call_named and `_dst_extents_refuse`): a word without
            # the dst check, a query, an operation that keeps no form, other than one dst, keywords, arrays, no X, a y,
            # or a table, sparse or TEXT X in the core's argument words; a dst whose extents or form are not the call's
            # with MOJOLEARN_FORM_STALE, before anything is written. (A plain MOJOLEARN_CALL_CHECK_DST without a kept
            # word is the core's extent check of an adapter's own dst: the stand-in sizes nothing and leaves it to the C
            # program's cases.)
            var kept = flags & (_KEPT_FIELDS | H_CALL_CHECK_DST)
            var fields = flags & ~H_CALL_NOTICES & ~H_CALL_CHECK_DST & ~_KEPT_FIELDS
            if ((flags & H_CALL_CHECK_DST) == 0 or (fields & H_QUERY_MASK) != 0 or not _plain_kept_op(op) or n_dst != 1
                    or n_keywords != 0 or n_arrays != 0 or x == 0 or y != 0
                    or ((x_dtype & H_X_TABLE) != 0 and not _is_number_table(x, x_dtype))
                    or (x_dtype & H_LAYOUT_SPARSE) != 0 or (x_dtype & 255) == H_DTYPE_TEXT):
                return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn core C API: a cached form requires one plain output, "
                    + "dense X, and no y or keywords")
            if dsts == 0 or _word(dsts, 0) == 0:
                return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn core C API: a cached form requires a nonempty "
                    + "destination")
            var kept_slot = _stand_in()
            var km = _method_for_call(kept_slot, cls, op, fields)
            var stale = km < 0 or kept_slot[].table.methods[km].output != H_OUTPUT_ROWS
            if not stale:
                ref m = kept_slot[].table.methods[km]
                var width = _width(m, cols)
                var dst_rank = _word(dst_ranks, 0) if dst_ranks != 0 else 0
                var dst_shape = _word(dst_shapes, 0) if dst_shapes != 0 else 0
                var dst_rows = _word(dst_shape, 0) if dst_shape != 0 and dst_rank >= 1 else 0
                var dst_cols = _word(dst_shape, 1) if dst_shape != 0 and dst_rank >= 2 else 1
                stale = (m.call_form != H_CALL_FORM_DST or _kept_word(rows, width, m.call_dtype, m.rank) != kept
                         or dst_rows != rows or max(dst_cols, 1) != max(width, 1))
            if stale:
                return _fail(H_FORM_STALE, "ValueError: mojolearn core C API: the cached output form changed")
        if (n_dst >= 1 and dsts != 0 and _word(dsts, 0) != 0 and dst_ranks != 0 and dst_shapes != 0 and dst_dtypes != 0
                and (_word(dst_dtypes, 0) & H_LAYOUT_STRIDED) == 0):
            var count = 1
            var shape = _word(dst_shapes, 0)
            for a in range(_word(dst_ranks, 0)):  # small-loop(the dst's axes)
                count *= _word(shape, a) if shape != 0 else 0
            var dt = _word(dst_dtypes, 0) & 0xFF
            if _item(dt) > 0:
                try:
                    _write_counting(_word(dsts, 0), dt, count, 1, False)
                except:
                    pass  # (a dtype the converter does not write: left as the caller gave it)
        if n_keywords > 0 and kinds == 0:
            return _fail(CAPI_ARGUMENTS, "mojolearn_member_call_named: kinds must not be NULL with n_keywords "
                + String(n_keywords))
        var record = "member op=" + String(op) + "\n"
        # every fit leaves the state fitted, a fit with no X too (MCMC.run, a sampler's fit: the core's fit takes no X
        # there); its features 1 when no X gave its columns
        if op == H_OP_FIT or op == H_OP_PARTIAL_FIT:
            var fit_slot = _stand_in()
            var fit_word = _lock_word(fit_slot)
            shared_slot_lock(fit_word)
            var s = _state_live(fit_slot, state)
            if s >= 0:
                fit_slot[].states[s].fitted = True
                fit_slot[].states[s].features = cols if cols > 0 else 1
                fit_slot[].states[s].outputs = y_cols if y_cols > 1 else 1
            shared_slot_unlock(fit_word)
        if x != 0:
            var xs = List[Int](length=8, fill=0)
            xs[0] = rows
            xs[1] = cols
            record += _describe_array(String("X"), x, 2, xs, x_dtype)
        if y != 0:
            var ys = List[Int](length=8, fill=0)
            ys[0] = y_rows
            ys[1] = y_cols
            var y_matrix = (y_dtype & H_LAYOUT_STRIDED) == 0 and (y_dtype & H_LAYOUT_Y_MATRIX) != 0
            record += _describe_array(String("y"), y, 2 if (y_matrix or y_cols > 1) else 1, ys,
                                      (y_dtype & ~H_LAYOUT_Y_MATRIX) if y_matrix else y_dtype)
        if weights != 0:
            var ws = List[Int](length=8, fill=0)
            ws[0] = weights_len
            record += _describe_array(String("sample_weight"), weights, 1, ws, weights_dtype)
        for i in range(n_keywords):  # small-loop(the keywords of one call)
            record += _describe_value(i, keywords, kinds, numbers, integers, texts, tuples, handles)
        if n_arrays > 0 and arrays != 0 and ranks != 0 and array_dtypes != 0:
            # the call's array block (a label set's samples, keyword arrays), each recorded as a function's arrays are
            for i in range(n_arrays):  # small-loop(the block arrays of one call)
                var key = _c_text(_word(array_keys, i)) if array_keys != 0 and _word(array_keys, i) != 0 else String("")
                var rank = _word(ranks, i)
                var shape_at = _word(shapes, i) if shapes != 0 else 0
                record += _describe_array(key, _word(arrays, i), rank, _extents(shape_at, rank), _word(array_dtypes, i))
        # lane w481: the call's output form, the dst count and whether a RESULT was asked ("out dst=<n> result=<0|1>"): a
        # sparse X's transform and fit output are asked with no dst and a RESULT
        record += "out dst=" + String(n_dst) + " result=" + String(1 if result != 0 else 0) + "\n"
        _keep(_LAST, record)
        _keep(_MEMBER, record)
        if value != 0:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=value)[] = 0.0
        if (op == H_OP_FIT or op == H_OP_PARTIAL_FIT) and _x_missing(x, rows, cols, x_dtype):
            return _fail(CAPI_REFUSED, _words("nan_refused"))
        var slot = _stand_in()
        var k = _method_for_call(slot, cls, op, flags)
        if (k >= 0 and (x_dtype & H_LAYOUT_SPARSE) != 0 and n_dst == 0 and result != 0
                and slot[].table.methods[k].output == H_OUTPUT_ROWS
                and slot[].table.methods[k].call_form != H_CALL_FORM_RESULT
                and slot[].table.methods[k].answer.byte_length() == 0):
            # lane w481: a rows method of a SPARSE X asked with no dst and a RESULT (C60 "output" "same" / "csr": a
            # transform, or a fit's fit output): the canned CSR parts data / indices / indptr / shape (canned.json group
            # "sparse_same"; storage, no computation)
            _put(result, result_mint(-1, _group(String("sparse_same"))))
            return CAPI_OK
        if k >= 0 and slot[].table.methods[k].answer.byte_length() > 0:
            # a class's own method (canned.json "methods" with "class" and "answer"): `_method_answer`
            ref own = slot[].table.methods[k]
            return _method_answer(state, own, n_keywords, kinds, numbers, integers, texts, n_arrays, ranks, shapes, n_dst,
                                  dsts, value, result)
        if k >= 0 and slot[].table.methods[k].call_form == H_CALL_FORM_RESULT and result != 0:
            ref m = slot[].table.methods[k]
            var canned = _group(m.group)
            var fields = List[ResultArray]()
            var present = List[UInt8]()
            var absent = False
            for o in range(len(m.outputs)):  # small-loop(the method's outputs: a few)
                var here = True
                if m.outputs[o].absent_when_false.byte_length() > 0:
                    var at = _find_key(n_keywords, keywords, m.outputs[o].absent_when_false)
                    if at >= 0:
                        var kind = _word(kinds, at)
                        if kind == H_VALUE_BOOL:
                            here = numbers != 0 and _f64(numbers, at) != 0.0
                        elif kind == H_VALUE_INT:
                            here = integers != 0 and _word(integers, at) != 0
                present.append(UInt8(1 if here else 0))
                if not here:
                    absent = True
                    continue
                for c in range(len(canned)):  # small-loop(the group's fields)
                    if canned[c].name == m.outputs[o].name:
                        fields.append(canned[c].copy())
            if absent:
                var e = List[Int](length=1, fill=len(present))
                fields.append(result_shaped(String("@present"), H_DTYPE_U8, e, present^))
            _put(result, result_mint(-1, fields^))
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


# ---- a class's own methods (a Session's tensors, optimizers, steps): ids minted and kept, never computed

comptime _TENSOR_WORDS = 10  # per kept id: the id, the rank of the array it was made from (-1 none), 8 extents


def _tensor_mint(state: Int, rank: Int, ext: List[Int]) raises -> Int:
    """A new id on state `state` (1, 2, .. per state: a counter is storage), kept with the rank and extents of the
    array it was made from (rank -1: made from no array)."""
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = _state_live(slot, state)
    var id = 0
    if s >= 0:
        slot[].states[s].minted += 1
        id = slot[].states[s].minted
        slot[].states[s].tensors.append(id)
        slot[].states[s].tensors.append(rank)
        for a in range(8):  # small-loop(eight extent words)
            slot[].states[s].tensors.append(ext[a] if a < len(ext) else 0)
    shared_slot_unlock(word)
    return id


def _tensor_shape(state: Int, id: Int) raises -> List[Int]:
    """The extents kept for id `id` of state `state` (an id made from no array: one element); an id the state never
    minted refused (raised) in the core's words (canned word "not_a_tensor")."""
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = _state_live(slot, state)
    var rank = -2
    var shape = List[Int]()
    if s >= 0:
        var at = 0
        while at + _TENSOR_WORDS <= len(slot[].states[s].tensors):  # small-loop(the ids one state minted: a few)
            if slot[].states[s].tensors[at] == id:
                rank = slot[].states[s].tensors[at + 1]
                for a in range(max(rank, 0)):  # small-loop(the kept axes: at most 8)
                    shape.append(slot[].states[s].tensors[at + 2 + a])
                break
            at += _TENSOR_WORDS
    shared_slot_unlock(word)
    if rank == -2:
        raise Error(_words("not_a_tensor").replace("{handle}", String(id)))
    if rank < 0:
        shape.append(1)
    return shape^


def _first_integer(n: Int, kinds: Int, numbers: Int, integers: Int) -> Int:
    """The call's first value as an integer (an INT its integer, any other its number), 0 with no value."""
    if n <= 0 or kinds == 0:
        return 0
    if (_word(kinds, 0) & ~_KIND_FLAGS) == H_VALUE_INT and integers != 0:
        return _word(integers, 0)
    return Int(_f64(numbers, 0)) if numbers != 0 else 0


def _path_answer(m: _Method, path: String, n_dst: Int, dsts: Int, result: Int) raises -> Int:
    """The canned answer of a Session's one call of what `path` names: the group "<method's group>:<path>", else the
    method's own. A field "@dst<k>" is the word of dst k (k one digit), a TEXT field "@refuse" the refusal."""
    var given = _group(m.group + ":" + path)
    if len(given) == 0:
        given = _group(m.group)
    var fields = List[ResultArray]()
    for k in range(len(given)):  # small-loop(one canned group's fields)
        if given[k].name == "@refuse":
            var words = given[k].data.copy()
            _ = words.pop()  # (the text's NUL)
            return _fail(CAPI_REFUSED, _text_of(words^))
        if given[k].name.startswith("@dst"):
            var at = Int(given[k].name.as_bytes()[4]) - 48
            if at < n_dst and dsts != 0 and _word(dsts, at) != 0:
                _put(_word(dsts, at), _word(Int(given[k].data.unsafe_ptr()), 0))
            continue
        fields.append(given[k].copy())
    _ = len(given)
    if result != 0:
        _put(result, result_mint(-1, fields^))
    return CAPI_OK


def _method_answer(state: Int, m: _Method, n: Int, kinds: Int, numbers: Int, integers: Int, texts: Int, n_arrays: Int,
                   ranks: Int, shapes: Int, n_dst: Int, dsts: Int, value: Int, result: Int) raises -> Int:
    """A call of a class's own method (`_Method.answer`), after its record (the call's dst 0 already holds the
    generic 1, 2, ..; it is written over here): "mint" / "tensor" a new id in dst 0 ("tensor": the call's first array's
    rank and extents kept with it); "state:<class>" a new state of that class, (family 0, handle) in dst 0's two words;
    "values" the method's first output as a float32 field of zeros of the shape kept for the id the call's first value
    names (an id never minted refused in the core's words); "scalar" its number in *value; "canned" its canned group
    whole; "path" the canned group of the path its first value names (`_path_answer`); "none" nothing. Nothing is
    computed."""
    var dst = _word(dsts, 0) if n_dst >= 1 and dsts != 0 else 0
    if m.answer == "mint" or m.answer == "tensor":
        var rank = -1
        var ext = List[Int](length=8, fill=0)
        if m.answer == "tensor" and n_arrays > 0 and ranks != 0:
            rank = _rank8(_word(ranks, 0))
            ext = _extents(_word(shapes, 0) if shapes != 0 else 0, rank)
        var id = _tensor_mint(state, rank, ext)
        if dst != 0:
            _put(dst, id)
        return CAPI_OK
    if m.answer.startswith("state:"):
        var handle = _state_new(String(m.answer[byte=6:]), False)
        if handle == 0:
            return _fail(CAPI_REFUSED, _words("state_table_full"))
        if dst != 0:
            _put(dst, 0)
            _put(dst + 8, handle)
        return CAPI_OK
    if m.answer == "scalar":
        if value != 0:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=value)[] = m.number
        return CAPI_OK
    if m.answer == "values":
        var shape = _tensor_shape(state, _first_integer(n, kinds, numbers, integers))
        var count = 1
        for a in range(len(shape)):  # small-loop(the kept axes)
            count *= shape[a]
        var name = m.outputs[0].name.copy() if len(m.outputs) > 0 else String("array")
        var fields = List[ResultArray]()
        fields.append(result_shaped(name^, H_DTYPE_F32, shape, List[UInt8](length=4 * count, fill=UInt8(0))))
        if result != 0:
            _put(result, result_mint(-1, fields^))
        return CAPI_OK
    if m.answer == "canned":
        if result != 0:
            _put(result, result_mint(-1, _group(m.group)))
        return CAPI_OK
    if m.answer == "path":
        var path = _c_text(_word(texts, 0)) if n > 0 and texts != 0 and _word(texts, 0) != 0 else String("")
        return _path_answer(m, path, n_dst, dsts, result)
    if m.answer == "none":
        return CAPI_OK
    return _fail(CAPI_REFUSED, _words("no_canned_form").replace("{op}", String(m.op)).replace("{flags}", m.answer))


# ---- model files and state blobs: the bytes as they arrive (the canned magic, NUL, the class name)


def _state_blob(state: Int) raises -> String:
    """The stand-in's model file / state blob of live state `state`: the canned magic, NUL, the class name, NUL, then
    its stored values, each "key US kind US number bits (hex) US integer US has-text US text RS" (US 0x1F, RS 0x1E), so
    a state loaded from it holds the values it was saved with (a pickle's get_params); a fitted state adds the row
    "@fitted" (the shape its fit left), so the loaded state is fitted too. Nothing else is encoded."""
    var cls = _state_class(state)
    var blob = _words("file_magic") + chr(0) + cls + chr(0)
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = _state_live(slot, state)
    if s >= 0:
        var us = chr(0x1F)
        for i in range(len(slot[].states[s].keys)):  # small-loop(the values one state holds)
            blob += slot[].states[s].keys[i] + us + String(slot[].states[s].kinds[i]) + us
            blob += _hex16(bitcast[DType.uint64](slot[].states[s].numbers[i])) + us
            blob += String(slot[].states[s].integers[i]) + us + ("1" if slot[].states[s].has_text[i] else "0") + us
            blob += slot[].states[s].texts[i] + chr(0x1E)
        if slot[].states[s].fitted:
            # the fitted mark and the shape the fit left, as one more row (key "@fitted": its integer the features,
            # its number bits the outputs), so a state loaded from a fitted one answers its canned attributes
            blob += String("@fitted") + us + "0" + us + _hex16(UInt64(slot[].states[s].outputs)) + us
            blob += String(slot[].states[s].features) + us + "0" + us + chr(0x1E)
    shared_slot_unlock(word)
    return blob^


def _file_out(state: Int, buf: Int, cap: Int, length: Int, what: String) -> Int:
    try:
        var blob = _state_blob(state)
        var b = blob.as_bytes()
        var n = len(b)
        _put_if(length, n)
        if buf == 0:
            return CAPI_OK
        if cap < n:
            return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn core C API: " + what + ": the buffer holds "
                + String(cap) + " bytes, the file needs " + String(n))
        var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)
        for k in range(n):  # small-loop(the blob's bytes: a few dozen)
            dst[k] = b[k]
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


def _file_class(bytes: Int, length: Int) raises -> String:
    """The class name the model bytes carry (up to its NUL); refused (raised) when they are not the stand-in's."""
    var magic = _words("file_magic").as_bytes()
    var head = len(magic) + 1
    var ok = bytes != 0 and length >= head
    if ok:
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=bytes)
        for k in range(len(magic)):  # small-loop(the magic's bytes)
            ok = ok and src[k] == magic[k]
        ok = ok and src[len(magic)] == 0
    if not ok:
        raise Error(_words("not_a_model").replace("{length}", String(length)))
    var rest = _bytes_at(bytes + head, length - head)
    var end = 0
    while end < len(rest) and rest[end] != 0:  # small-loop(the class name's bytes)
        end += 1
    if end == 0 or end >= 96:
        raise Error(_words("no_class"))
    return _text_of(_bytes_at(bytes + head, end))


def _hex_word(text: String) -> UInt64:
    var bits = UInt64(0)
    var b = text.as_bytes()
    for k in range(len(b)):  # small-loop(16 nibbles)
        bits = (bits << UInt64(4)) | UInt64(_hex_nibble(Int(b[k])))
    return bits


def _restore_values(handle: Int, bytes: Int, length: Int, cls: String) raises:
    """The stored values a blob carries after its class name (`_state_blob`), kept on the loaded state `handle`."""
    var head = _words("file_magic").byte_length() + 1 + cls.byte_length() + 1
    if length <= head:
        return
    var text = _text_of(_bytes_at(bytes + head, length - head))
    var slot = _stand_in()
    var word = _lock_word(slot)
    var s = _state_live(slot, handle)
    for row in text.split(chr(0x1E)):  # small-loop(the values one blob carries)
        var parts = String(row).split(chr(0x1F))
        if len(parts) < 6:
            continue
        var number = bitcast[DType.float64](_hex_word(String(parts[2])))
        shared_slot_lock(word)
        if s >= 0 and String(parts[0]) == "@fitted":
            slot[].states[s].fitted = True
            slot[].states[s].features = atol(String(parts[3]))
            slot[].states[s].outputs = Int(_hex_word(String(parts[2])))
        elif s >= 0:
            slot[].states[s].set_value(String(parts[0]), atol(String(parts[1])), number, atol(String(parts[3])),
                                       String(parts[5]), String(parts[4]) == "1")
        shared_slot_unlock(word)


def _file_load(what: String, bytes: Int, length: Int, expected: Int, family: Int, state: Int) -> Int:
    if family == 0 or state == 0:
        return _fail(CAPI_ARGUMENTS, what + ": family and state must not be NULL")
    try:
        var total = 0
        if bytes != 0:
            var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=bytes)
            for i in range(length):  # small-loop(the bytes of one model file: a few dozen)
                total += Int(src[i])
        var cls = String("")
        var refusal = String("")
        try:
            cls = _file_class(bytes, length)
        except error:
            refusal = String(error)
        var want = _c_text(expected)
        _keep(_LAST, "load " + what + " bytes=" + String(length) + " sum=" + String(total) + " class=" + cls
            + " expected=" + want + "\n")
        _keep(_MEMBER, "load " + what + " bytes=" + String(length) + " sum=" + String(total) + " class=" + cls
            + " expected=" + want + "\n")
        if refusal.byte_length() > 0:
            return _fail(CAPI_REFUSED, refusal^)
        if want.byte_length() > 0 and want != cls:
            return _fail(CAPI_REFUSED, _words("wrong_class").replace("{class}", cls).replace("{expected}", want))
        var handle = _state_new(cls, False)
        if handle == 0:
            return _fail(CAPI_REFUSED, _words("state_table_full"))
        _restore_values(handle, bytes, length, cls)
        _put(family, 0)
        _put(state, handle)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_model_save(family: Int, state: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    return _file_out(state, buf, cap, length, String("mojolearn_model_save"))


@export
def mojolearn_state_save(family: Int, state: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    return _file_out(state, buf, cap, length, String("mojolearn_state_save"))


@export
def mojolearn_model_load(bytes: Int, length: Int, device: Int, family: Int, state: Int) abi("C") -> Int:
    return _file_load(String("model_load"), bytes, length, 0, family, state)


@export
def mojolearn_model_load_as(bytes: Int, length: Int, device: Int, expected: Int, family: Int, state: Int) abi("C") -> Int:
    return _file_load(String("model_load_as"), bytes, length, expected, family, state)


@export
def mojolearn_state_load(bytes: Int, length: Int, device: Int, expected: Int, family: Int, state: Int) abi("C") -> Int:
    return _file_load(String("state_load"), bytes, length, expected, family, state)


def _raising_mojolearn_model_format(bytes: Int, length: Int, buf: Int, cap: Int, len_out: Int) raises -> Int:
    _ = _file_class(bytes, length)
    return _text_out("mojolearn_model_format", _words("file_format"), buf, cap, len_out)


def _raising_mojolearn_state_class(bytes: Int, length: Int, buf: Int, cap: Int, length_out: Int) raises -> Int:
    return _text_out("mojolearn_state_class", _file_class(bytes, length), buf, cap, length_out)


def _raising_mojolearn_device_word(device: Int, is_text: Int, word: Int) raises -> Int:
    """`device` as the core's device word (NULL: DEFAULT; 'gpu', 'cpu'); any other refused in the canned words."""
    if word == 0:
        return _fail(CAPI_REFUSED, "ValueError: mojolearn_device_word: word is NULL")
    if device == 0:
        _put(word, H_DEVICE_DEFAULT)
        return CAPI_OK
    var text = _c_text(device)
    if is_text != 0 and text == "gpu":
        _put(word, H_DEVICE_GPU)
        return CAPI_OK
    if is_text != 0 and text == "cpu":
        _put(word, H_DEVICE_CPU)
        return CAPI_OK
    var shown = text.copy()
    if is_text != 0:
        shown = "'" + text + "'"
    return _fail(CAPI_REFUSED, _words("device_refused").replace("{device}", shown))


# ---- the verify's forms: a canned two-lane report (its second lane DIFFERS under the tamper flag), one coverage row


def _raising_mojolearn_verify_find(name: Int, lane: Int) raises -> Int:
    """The lane of a verify test by name, as the canned report names them (words verify_lane_0, verify_lane_1); any
    other name refused in the core's KeyError form. Records 'verify_find <name>', so a forms case checks that an
    adapter's verify passes the test's name as given."""
    if name == 0 or lane == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_verify_find: name and lane must not be NULL")
    var text = _c_text(name)
    var record = "verify_find " + text + "\n"
    _keep(_LAST, record)
    _keep(_MEMBER, record)
    if text == _words("verify_lane_0"):
        _put(lane, 0)
    elif text == _words("verify_lane_1"):
        _put(lane, 1)
    else:
        return _fail(CAPI_REFUSED, _words("verify_no_test").replace("{name}", text))
    return CAPI_OK


def _raising_mojolearn_verify_run(lane: Int, flags: Int, result: Int) raises -> Int:
    if result == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_verify_run: result must not be NULL")
    _put(result, 0)
    var record = "verify_run lane=" + String(lane) + " flags=" + String(flags) + "\n"
    _keep(_LAST, record)
    _keep(_MEMBER, record)
    if flags != 0 and flags != H_VERIFY_FLAG_TAMPER:
        return _fail(CAPI_REFUSED, _words("verify_bad_flag").replace("{flags}", String(flags)))
    _put(result, result_mint(-1, _group(String("verify_run_tamper") if flags == H_VERIFY_FLAG_TAMPER
                                        else String("verify_run"))))
    return CAPI_OK


def _raising_mojolearn_verify_coverage(result: Int) raises -> Int:
    if result == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_verify_coverage: result must not be NULL")
    _put(result, 0)
    _keep(_LAST, String("verify_coverage\n"))
    _keep(_MEMBER, String("verify_coverage\n"))
    _put(result, result_mint(-1, _group(String("verify_coverage"))))
    return CAPI_OK


# ---- DLPACK AND ARROW (src/capi/mojolearn_core.h "DLPACK AND THE ARROW C DATA INTERFACE"). IN: a caller's managed
# tensor described by copying its own fields into the descriptor's words (the extents as given, each element stride
# times the element's bytes, or the C-order steps when it gives none: the header's byte strides), a CUDA / ROCm tensor
# as the device words, Metal and any other device refused in the core's words (canned.json "words" dlpack_*). OUT: a
# caller's array lent over its own bytes, the managed tensor or the Arrow structs filled from its descriptor, the
# caller's release(context) called once when the last of them is released, and counted (stub.lends: "lent",
# "released"). Nothing is converted or copied; no element is read.

comptime _W64 = MutPointer[Int64, MutUntrackedOrigin]
comptime _W32 = MutPointer[Int32, MutUntrackedOrigin]
comptime _WU32 = MutPointer[UInt32, MutUntrackedOrigin]
comptime _WU16 = MutPointer[UInt16, MutUntrackedOrigin]
comptime _WU8 = MutPointer[UInt8, MutUntrackedOrigin]
comptime _WU64 = MutPointer[UInt64, MutUntrackedOrigin]
#: a DLPack deleter or an Arrow release, and the caller's lend release: void (*)(void *)
comptime _Callback = def(Int) thin abi("C") -> NoneType
#: the words before a lend's structs: the caller's release, its context, the holders left, 1 for a read-only DLPack lend
comptime _LEND_HEAD = 4
#: a DLPack lend: a versioned tensor's 80 bytes (10 words), 8 shape and 8 stride words
comptime _DL_WORDS = 26
#: an Arrow lend: child schema 9, child array 10, buffers 3, child buffers 2, two children pointers, the two format
#: texts 24 bytes each, the child's name "item" in one word
comptime _ARROW_WORDS = 33


def _callback_of(code: Int) -> _Callback:
    var word = code
    var callback = Pointer(to=word).unsafe_bitcast[_Callback]()[]
    _ = word
    return callback


def _callback_word(callback: _Callback) -> Int:
    var held = callback
    var code = Pointer(to=held).unsafe_bitcast[Int]()[]
    _ = held
    return code


def _dl_dtype(code: Int, bits: Int, lanes: Int) -> Int:
    """The header dtype word of a DLPack element type (kDLInt 0, kDLUInt 1, kDLFloat 2, kDLBfloat 4, kDLComplex 5,
    kDLBool 6), -1 for one with no word."""
    if lanes != 1:
        return -1
    if code == 0:
        return H_DTYPE_I8 if bits == 8 else (H_DTYPE_I16 if bits == 16 else (H_DTYPE_I32 if bits == 32 else (
            H_DTYPE_I64 if bits == 64 else -1)))
    if code == 1:
        return H_DTYPE_U8 if bits == 8 else (H_DTYPE_U16 if bits == 16 else (H_DTYPE_U32 if bits == 32 else (
            H_DTYPE_U64 if bits == 64 else -1)))
    if code == 2:
        return H_DTYPE_F16 if bits == 16 else (H_DTYPE_F32 if bits == 32 else (H_DTYPE_F64 if bits == 64 else -1))
    if code == 4:
        return H_DTYPE_BF16 if bits == 16 else -1
    if code == 5:
        return H_DTYPE_C64 if bits == 64 else (H_DTYPE_C128 if bits == 128 else -1)
    if code == 6:
        return H_DTYPE_BOOL if bits == 8 else -1
    return -1


def _dl_code_bits(dtype: Int) -> Int:
    """The DLPack (code << 8 | bits) of a header dtype word (the inverse of `_dl_dtype`), -1 for one DLPack has no
    element type for (TEXT, date-time, BOOL32, NONE, ESTIMATOR)."""
    for code in range(7):  # small-loop(the DLPack type codes)
        for shift in range(3, 8):  # small-loop(8 .. 128 bits)
            if _dl_dtype(code, 1 << shift, 1) == dtype:
                return (code << 8) | (1 << shift)
    return -1


# (Deleted, lane w691: `_raising_mojolearn_dlpack_describe`, the stand-in's export of the deleted
# mojolearn_dlpack_describe; the direct form's description below is the one reader of a caller's tensor.)


def _stand_in_describe(managed: Int, flags: Int, descriptor: Int, info: Int) raises -> Int:
    """A caller's DLManagedTensor (flags MOJOLEARN_DLPACK_VERSIONED: a DLManagedTensorVersioned) as the 22 descriptor
    words and info's 4 (the core's words, core/dlpack_in.mojo `dlpack_describe`); refused in the core's words with
    nothing written. Borrowed: nothing is released (the deleter is the caller's, or mojolearn_dlpack_free's). The
    direct form's description (a call's array in MOJOLEARN_LAYOUT_DLPACK, `_describe_array`, `_sizing_array`)."""
    if managed == 0 or descriptor == 0 or info == 0:
        return _fail(CAPI_ARGUMENTS, "ValueError: a DLPack tensor: the tensor, its description and info must not be "
            + "NULL")
    var tensor = managed
    var writable = 1
    if (flags & H_DLPACK_VERSIONED) != 0:
        var major = Int(_WU32(unsafe_from_address=managed)[])
        var minor = Int(_WU32(unsafe_from_address=managed + 4)[])
        if major != 1:
            return _fail(CAPI_REFUSED, _words("dlpack_major").replace("{major}", String(major)).replace(
                "{minor}", String(minor)))
        if (Int(_WU64(unsafe_from_address=managed + 24)[]) & 1) != 0:  # DLPACK_FLAG_BITMASK_READ_ONLY
            writable = 0
        tensor = managed + 32
    else:
        # lane w701a: this library's own 0.x lend is known by its deleter; its block says whether it is read-only (the
        # core's rule, core/interchange_out.mojo `dlpack_export_read_only`)
        var deleter: _Callback = _lend_dl_delete
        if Int(_W64(unsafe_from_address=managed + 56)[]) == _callback_word(deleter):
            var block = Int(_W64(unsafe_from_address=managed + 48)[])
            if block != 0 and Int(_W64(unsafe_from_address=block)[3]) != 0:
                writable = 0
    var data = Int(_W64(unsafe_from_address=tensor)[])
    var device_type = Int(_W32(unsafe_from_address=tensor + 8)[])
    var device_id = Int(_W32(unsafe_from_address=tensor + 12)[])
    var rank = Int(_W32(unsafe_from_address=tensor + 16)[])
    var code = Int(_WU8(unsafe_from_address=tensor + 20)[])
    var bits = Int(_WU8(unsafe_from_address=tensor + 21)[])
    var lanes = Int(_WU16(unsafe_from_address=tensor + 22)[])
    var shape = Int(_W64(unsafe_from_address=tensor + 24)[])
    var strides = Int(_W64(unsafe_from_address=tensor + 32)[])
    var byte_offset = Int(_WU64(unsafe_from_address=tensor + 40)[])
    if rank < 0 or rank > 8:
        return _fail(CAPI_REFUSED, _words("dlpack_rank").replace("{rank}", String(rank)))
    if rank > 0 and shape == 0:
        return _fail(CAPI_REFUSED, "ValueError: a DLPack tensor of " + String(rank) + " dimensions with a NULL shape")
    var dtype = _dl_dtype(code, bits, lanes)
    if dtype < 0:
        return _fail(CAPI_REFUSED, _words("dlpack_type").replace("{code}", String(code)).replace(
            "{bits}", String(bits)).replace("{lanes}", String(lanes)))
    var host = device_type == 1 or device_type == 3 or device_type == 11  # kDLCPU, kDLCUDAHost, kDLROCMHost
    var vendor = H_VENDOR_CUDA if (device_type == 2 or device_type == 13) else (
        H_VENDOR_HIP if device_type == 10 else -1)  # kDLCUDA, kDLCUDAManaged; kDLROCM
    if not host and vendor < 0:
        var key = String("dlpack_metal") if device_type == 8 else String("dlpack_device")
        return _fail(CAPI_REFUSED, _words(key).replace("{device}", String(device_type)))
    var sp = _W64(unsafe_from_address=shape)
    var count = 1
    for a in range(rank):  # small-loop(the tensor's axes: at most 8)
        if Int(sp[a]) < 0:
            return _fail(CAPI_REFUSED, "ValueError: a DLPack tensor with the negative extent " + String(Int(sp[a])))
        count *= Int(sp[a])
    if data == 0 and count > 0:  # (core/dlpack_in.mojo `dlpack_describe`: the same refusal, last before any word)
        return _fail(CAPI_REFUSED, "ValueError: a DLPack tensor of " + String(count) + " elements with a NULL data "
            + "pointer")
    var words = _W64(unsafe_from_address=descriptor)
    for w in range(H_STRIDED_WORDS):  # small-loop(the descriptor's 22 words)
        words[w] = Int64(0)
    words[0] = Int64(data + byte_offset)
    words[1] = Int64(dtype)
    words[2] = Int64(rank)
    if not host:
        words[3] = Int64(vendor)
        words[4] = Int64(device_id)
    var item = _item(dtype)
    var step = item
    var a = rank - 1
    while a >= 0:  # small-loop(the tensor's axes, last first)
        words[6 + a] = Int64(Int(sp[a]))
        if strides != 0:
            words[14 + a] = Int64(Int(_W64(unsafe_from_address=strides)[a]) * item)  # elements -> bytes
        else:
            words[14 + a] = Int64(step)  # compact C order
        step *= max(Int(sp[a]), 1)
        a -= 1
    var out_info = _W64(unsafe_from_address=info)
    out_info[0] = Int64(H_LAYOUT_STRIDED if host else (H_LAYOUT_DEVICE | dtype))
    out_info[1] = Int64(writable)
    out_info[2] = Int64(rank)
    out_info[3] = Int64(0)
    return CAPI_OK


def _raising_mojolearn_dlpack_free(managed: Int, flags: Int) raises -> Int:
    """The tensor's deleter called once (DLManagedTensor's @56, DLManagedTensorVersioned's @16) when it has one."""
    if managed == 0:
        return CAPI_OK
    var code = Int(_W64(unsafe_from_address=managed + (16 if (flags & H_DLPACK_VERSIONED) != 0 else 56))[])
    if code != 0:
        _callback_of(code)(managed)
    return CAPI_OK


def _raising_mojolearn_arrow_release(array: Int, schema: Int) raises -> Int:
    """Each struct's release (ArrowArray @ word 8, ArrowSchema @ word 7) called when it is set (a released struct's is
    NULL: nothing is called)."""
    if array != 0:
        var code = Int(_W64(unsafe_from_address=array)[8])
        if code != 0:
            _callback_of(code)(array)
    if schema != 0:
        var code = Int(_W64(unsafe_from_address=schema)[7])
        if code != 0:
            _callback_of(code)(schema)
    return CAPI_OK


def _lend_new(words: Int, release: Int, context: Int, refs: Int) raises -> Int:
    """A lend's block (`_LEND_HEAD` words, then `words` zero words for its structs), counted as one lend."""
    var p = alloc[Int64](_LEND_HEAD + words)
    for w in range(_LEND_HEAD + words):  # small-loop(one lend's words: a few dozen)
        p[w] = Int64(0)
    p[0] = Int64(release)
    p[1] = Int64(context)
    p[2] = Int64(refs)
    var slot = _stand_in()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    slot[].lends += 1
    shared_slot_unlock(word)
    return Int(p)


def _lend_drop(block: Int):
    """One holder of the lend at `block` gone; the last one counts the release, frees the block and calls the
    caller's release(context), once. Any thread; never raises."""
    if block == 0:
        return
    var p = _W64(unsafe_from_address=block)
    var last = False
    try:
        var slot = _stand_in()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        p[2] = p[2] - 1
        last = p[2] == 0
        if last:
            slot[].lend_releases += 1
        shared_slot_unlock(word)
    except:
        return
    if not last:
        return
    var release = Int(p[0])
    var context = Int(p[1])
    p.free()
    if release != 0:
        _callback_of(release)(context)


def _lend_counts(releases: Bool) -> Int:
    try:
        var slot = _stand_in()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var count = slot[].lend_releases if releases else slot[].lends
        shared_slot_unlock(word)
        return count
    except:
        return -1


def _lend_dl_delete_versioned(managed: Int) abi("C") -> NoneType:
    """A lent DLManagedTensorVersioned's deleter: manager_ctx @8 is the lend's block."""
    if managed != 0:
        _lend_drop(Int(_W64(unsafe_from_address=managed + 8)[]))
    return None


def _lend_dl_delete(managed: Int) abi("C") -> NoneType:
    """A lent DLManagedTensor's deleter: manager_ctx @48 is the lend's block."""
    if managed != 0:
        _lend_drop(Int(_W64(unsafe_from_address=managed + 48)[]))
    return None


def _lend_release_children(children: Int, n: Int, release_word: Int):
    """Each child struct still unreleased released (a child the consumer moved out has a NULL release)."""
    for i in range(n):  # small-loop(a struct's children: at most one here)
        var child = Int(_W64(unsafe_from_address=children)[i])
        if child != 0:
            var code = Int(_W64(unsafe_from_address=child)[release_word])
            if code != 0:
                _callback_of(code)(child)


def _lend_arrow_array_release(array: Int) abi("C") -> NoneType:
    """A lent ArrowArray's release: its children first, then it is marked released and its holder dropped."""
    if array == 0:
        return None
    var w = _W64(unsafe_from_address=array)
    if w[8] == 0:
        return None
    _lend_release_children(Int(w[6]), Int(w[4]), 8)
    var block = Int(w[9])
    w[8] = 0
    _lend_drop(block)
    return None


def _lend_arrow_schema_release(schema: Int) abi("C") -> NoneType:
    """A lent ArrowSchema's release, as `_lend_arrow_array_release`."""
    if schema == 0:
        return None
    var w = _W64(unsafe_from_address=schema)
    if w[7] == 0:
        return None
    _lend_release_children(Int(w[5]), Int(w[4]), 7)
    var block = Int(w[8])
    w[7] = 0
    _lend_drop(block)
    return None


def _lent_array(descriptor: Int, mut ext: List[Int], mut strides: List[Int]) raises -> Int:
    """The rank of the caller's descriptor, its extents and byte strides read into `ext` / `strides`; raised in the
    core's words (core/interchange_out.mojo `export_source_of_descriptor`, the same checks in the same order): a rank
    outside 0 .. 8, flags other than 0 (a lend is native elements), a dtype with no element, a negative extent, a NULL
    data pointer of a non-empty array."""
    var w = _W64(unsafe_from_address=descriptor)
    var rank = Int(w[2])
    if rank < 0 or rank > 8:
        raise Error("ValueError: an array of rank " + String(rank) + " (0 .. 8 are lent)")
    if Int(w[4]) != 0:
        raise Error(_words("lend_flags").replace("{flags}", String(Int(w[4]))))
    if _item(Int(w[1])) == 0:
        raise Error("TypeError: a lent array of dtype word " + String(Int(w[1])) + ": not an element type")
    var count = 1
    for a in range(rank):  # small-loop(the axes: at most 8)
        var extent = Int(w[6 + a])
        if extent < 0:
            raise Error("ValueError: a lent array with the negative extent " + String(extent))
        ext[a] = extent
        strides[a] = Int(w[14 + a])
        count *= extent
    if Int(w[0]) == 0 and count > 0:
        raise Error("ValueError: a lent array of " + String(count) + " elements with a NULL data pointer")
    return rank


def _put_c_text(address: Int, text: String):
    var b = text.as_bytes()
    var dst = _WU8(unsafe_from_address=address)
    for k in range(len(b)):  # small-loop(a format text's few bytes)
        dst[k] = b[k]
    dst[len(b)] = 0


def _raising_mojolearn_sparse_write(src: Int, dst: Int, flags: Int, nnz: Int) raises -> Int:
    """The core's own body (core/sparse_write.mojo), as the RESULT readers are: what a language makes of a sparse answer
    is checked against real values."""
    _put_if(nnz, sparse_write(src, dst, flags))
    return CAPI_OK


def _raising_mojolearn_dlpack_lend(descriptor: Int, flags: Int, release: Int, context: Int,
                                   managed: Int) raises -> Int:
    """The caller's array as a DLPack managed tensor over its own bytes (kDLCPU, element strides; versioned with
    MOJOLEARN_DLPACK_VERSIONED, READ_ONLY with MOJOLEARN_DLPACK_READ_ONLY), *managed its address; its deleter drops
    the lend (`_lend_drop`). Refused in the core's words before anything is made."""
    if descriptor == 0 or managed == 0:
        return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn_dlpack_lend: descriptor and managed must not be NULL")
    var ext = List[Int](length=8, fill=0)
    var strides = List[Int](length=8, fill=0)
    var rank = _lent_array(descriptor, ext, strides)
    var data = Int(_W64(unsafe_from_address=descriptor)[0])
    var dtype = Int(_W64(unsafe_from_address=descriptor)[1])
    var code_bits = _dl_code_bits(dtype)
    if code_bits < 0:
        return _fail(CAPI_REFUSED, _words("lend_type").replace("{dtype}", String(dtype)))
    var item = (code_bits & 255) // 8
    for a in range(rank):  # small-loop(the axes: at most 8)
        if strides[a] % item != 0:
            return _fail(CAPI_REFUSED, "ValueError: a byte stride of " + String(strides[a]) + " is not a whole number "
                + "of " + String(item) + "-byte elements: DLPack strides count elements")
    var versioned = (flags & H_DLPACK_VERSIONED) != 0
    var block = _lend_new(_DL_WORDS, release, context, 1)
    _W64(unsafe_from_address=block)[3] = Int64(1) if (flags & H_DLPACK_READ_ONLY) != 0 else Int64(0)
    var base = block + 8 * _LEND_HEAD
    var shape_at = base + 80
    var strides_at = base + 144
    for a in range(rank):  # small-loop(the axes: at most 8)
        _W64(unsafe_from_address=shape_at)[a] = Int64(ext[a])
        _W64(unsafe_from_address=strides_at)[a] = Int64(strides[a] // item)
    var tensor = base + (32 if versioned else 0)
    if versioned:
        _WU32(unsafe_from_address=base)[] = UInt32(1)  # version 1.0
        _WU32(unsafe_from_address=base + 4)[] = UInt32(0)
        _W64(unsafe_from_address=base + 8)[] = Int64(block)  # manager_ctx
        var deleter: _Callback = _lend_dl_delete_versioned
        _W64(unsafe_from_address=base + 16)[] = Int64(_callback_word(deleter))
        _WU64(unsafe_from_address=base + 24)[] = UInt64(1) if (flags & H_DLPACK_READ_ONLY) != 0 else UInt64(0)
    else:
        _W64(unsafe_from_address=base + 48)[] = Int64(block)  # manager_ctx
        var deleter: _Callback = _lend_dl_delete
        _W64(unsafe_from_address=base + 56)[] = Int64(_callback_word(deleter))
    _W64(unsafe_from_address=tensor)[] = Int64(data if data != 0 else base)  # (never NULL: some consumers refuse it)
    _W32(unsafe_from_address=tensor + 8)[] = Int32(1)  # kDLCPU
    _W32(unsafe_from_address=tensor + 12)[] = Int32(0)
    _W32(unsafe_from_address=tensor + 16)[] = Int32(rank)
    _WU8(unsafe_from_address=tensor + 20)[] = UInt8(code_bits >> 8)
    _WU8(unsafe_from_address=tensor + 21)[] = UInt8(code_bits & 255)
    _WU16(unsafe_from_address=tensor + 22)[] = UInt16(1)
    _W64(unsafe_from_address=tensor + 24)[] = Int64(shape_at)
    _W64(unsafe_from_address=tensor + 32)[] = Int64(strides_at)
    _WU64(unsafe_from_address=tensor + 40)[] = UInt64(0)
    _put(managed, base)
    return CAPI_OK


def _arrow_format(dtype: Int) -> String:
    """The Arrow primitive format of a header dtype word, "" for one with no zero-copy form."""
    if dtype == H_DTYPE_F32:
        return String("f")
    if dtype == H_DTYPE_F64:
        return String("g")
    if dtype == H_DTYPE_F16:
        return String("e")
    if dtype == H_DTYPE_I8:
        return String("c")
    if dtype == H_DTYPE_I16:
        return String("s")
    if dtype == H_DTYPE_I32:
        return String("i")
    if dtype == H_DTYPE_I64:
        return String("l")
    if dtype == H_DTYPE_U8:
        return String("C")
    if dtype == H_DTYPE_U16:
        return String("S")
    if dtype == H_DTYPE_U32:
        return String("I")
    if dtype == H_DTYPE_U64:
        return String("L")
    return String("")


def _raising_mojolearn_arrow_lend(descriptor: Int, release: Int, context: Int, array: Int, schema: Int) raises -> Int:
    """The caller's array into its ArrowArray / ArrowSchema over its own bytes: rank 0 / 1 a primitive array, rank 2
    a fixed-size list "+w:<cols>" of the rows; each struct's release drops the lend (`_lend_drop`). Refused in the
    core's words before anything is written: rank above 2, a strided array, a dtype Arrow has no zero-copy form of.
    The structs' words are the ones core/interchange_out.mojo `export_arrow` writes, field for field (the stand-in
    cannot import that module: it pulls in the admission code); the interchange native check
    (`test_a_lent_matrix_is_a_fixed_size_list_arrow_imports`) holds the core's rank-2 words to the same list."""
    if descriptor == 0 or array == 0 or schema == 0:
        return _fail(CAPI_ARGUMENTS, "ValueError: the ArrowArray and ArrowSchema to fill must not be NULL")
    var ext = List[Int](length=8, fill=0)
    var strides = List[Int](length=8, fill=0)
    var rank = _lent_array(descriptor, ext, strides)
    var data = Int(_W64(unsafe_from_address=descriptor)[0])
    var dtype = Int(_W64(unsafe_from_address=descriptor)[1])
    var format = _arrow_format(dtype)
    if format.byte_length() == 0:
        return _fail(CAPI_REFUSED, _words("arrow_type").replace("{dtype}", String(dtype)))
    if rank > 2:
        return _fail(CAPI_REFUSED, _words("arrow_rank").replace("{rank}", String(rank)))
    var step = _item(dtype)
    var a = rank - 1
    while a >= 0:  # small-loop(the axes, last first)
        if ext[a] > 1 and strides[a] != step:
            return _fail(CAPI_REFUSED, _words("arrow_strided"))
        step *= max(ext[a], 1)
        a -= 1
    var rows = 1 if rank == 0 else ext[0]
    var cols = ext[1] if rank == 2 else 1
    var listed = rank == 2
    var block = _lend_new(_ARROW_WORDS, release, context, 4 if listed else 2)
    var base = block + 8 * _LEND_HEAD
    var child_schema = base
    var child_array = base + 8 * 9
    var buffers = child_array + 8 * 10
    var child_buffers = buffers + 8 * 3
    var schema_children = child_buffers + 8 * 2
    var array_children = schema_children + 8
    var top_text = array_children + 8
    var child_text = top_text + 24
    var name_text = child_text + 24
    _put_c_text(top_text, ("+w:" + String(cols)) if listed else format)
    _put_c_text(child_text, format)
    _put_c_text(name_text, String("item"))
    var array_release: _Callback = _lend_arrow_array_release
    var schema_release: _Callback = _lend_arrow_schema_release
    var array_word = Int64(_callback_word(array_release))
    var schema_word = Int64(_callback_word(schema_release))
    var bytes_at = data if data != 0 else base
    var s = _W64(unsafe_from_address=schema)
    var arr = _W64(unsafe_from_address=array)
    for w in range(9):  # small-loop(ArrowSchema's words)
        s[w] = Int64(0)
    for w in range(10):  # small-loop(ArrowArray's words)
        arr[w] = Int64(0)
    s[0] = Int64(top_text)
    s[7] = schema_word
    s[8] = Int64(block)
    arr[0] = Int64(rows)
    arr[8] = array_word
    arr[9] = Int64(block)
    arr[5] = Int64(buffers)
    var b = _W64(unsafe_from_address=buffers)
    if listed:
        var cs = _W64(unsafe_from_address=child_schema)
        var ca = _W64(unsafe_from_address=child_array)
        cs[0] = Int64(child_text)
        cs[1] = Int64(name_text)  # Arrow's list child "item" (Arrow C++'s import refuses a child with a NULL name)
        cs[3] = Int64(2)  # ARROW_FLAG_NULLABLE, as Arrow's own list child
        cs[7] = schema_word
        cs[8] = Int64(block)
        ca[0] = Int64(rows * cols)
        ca[3] = 2
        ca[5] = Int64(child_buffers)
        ca[8] = array_word
        ca[9] = Int64(block)
        _W64(unsafe_from_address=child_buffers)[1] = Int64(bytes_at)
        _W64(unsafe_from_address=schema_children)[] = Int64(child_schema)
        _W64(unsafe_from_address=array_children)[] = Int64(child_array)
        s[4] = 1
        s[5] = Int64(schema_children)
        arr[3] = 1
        arr[4] = 1
        arr[6] = Int64(array_children)
    else:
        arr[3] = 2
        b[1] = Int64(bytes_at)
    return CAPI_OK


# ---- the RESULT readers: the C library's own bodies (capi/result_c.mojo) over the core's store, their shells
# generated (shells.json "forward")


@export
def mojolearn_result_free(result: Int) abi("C") -> Int:
    # the stand-in's RESULTs own no state (the real library frees the states a result owned here)
    var owned = result_release_states(result)
    _ = len(owned)
    return CAPI_OK


@export
def mojolearn_result_digest(result: Int, name: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    """64 hex digits over the fields in order (names, bytes, dtypes): FNV-1a in four lanes. Not the core's digest: the
    stand-in promises only that equal RESULTs answer equal text and a different field changes it."""
    if name == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_result_digest: name must not be NULL")
    try:
        var kept = result_at(result)
        var h = List[UInt64]()
        h.append(UInt64(0xCBF29CE484222325))
        h.append(UInt64(0x84222325CBF29CE4))
        h.append(UInt64(0x100000001B3))
        h.append(UInt64(0x9E3779B97F4A7C15))
        var prime = UInt64(0x100000001B3)
        for i in range(len(kept[].arrays)):  # small-loop(the fields of one result)
            ref f = kept[].arrays[i]
            if f.name == "notices" or f.name == "notice_categories":
                continue
            var nb = f.name.as_bytes()
            for k in range(len(nb)):  # small-loop(one name's bytes)
                h[k & 3] = (h[k & 3] ^ UInt64(Int(nb[k]))) * prime
            for k in range(len(f.data)):  # small-loop(one canned field's bytes: a few dozen)
                h[k & 3] = (h[k & 3] ^ UInt64(Int(f.data[k]))) * prime
            h[0] = (h[0] ^ UInt64(f.dtype)) * prime
        return _text_out("mojolearn_result_digest", _hex16(h[0]) + _hex16(h[1]) + _hex16(h[2]) + _hex16(h[3]), buf,
                         cap, length)
    except error:
        return _fail(CAPI_REFUSED, String(error))


# ---- the function directory: the canned stub.* functions, then the schema's (expected_calls.json)


def _bad_function(function: Int, total: Int) -> Int:
    return _fail(CAPI_ARGUMENTS, "mojolearn core C API: function " + String(function)
        + " is not a function of this library (0 .. " + String(total - 1) + ")")


@export
def mojolearn_function_count() abi("C") -> Int:
    try:
        return len(_stand_in()[].table.functions)
    except:
        return 0


def _raising_mojolearn_function_name(index: Int, buf: Int, cap: Int, length: Int) raises -> Int:
    var slot = _stand_in()
    if index < 0 or index >= len(slot[].table.functions):
        return _bad_function(index, len(slot[].table.functions))
    return _text_out("mojolearn_function_name", slot[].table.functions[index].path, buf, cap, length)


def _raising_mojolearn_function_find(name: Int, function: Int) raises -> Int:
    if name == 0 or function == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_function_find: name and function must not be NULL")
    var slot = _stand_in()
    var path = _c_text(name)
    for i in range(len(slot[].table.functions)):  # small-loop(the directory: the stub's and the typed cases')
        if slot[].table.functions[i].path == path:
            _put(function, i)
            return CAPI_OK
    return _fail(CAPI_REFUSED, _words("no_function").replace("{name}", path))


def _raising_mojolearn_function_describe(function: Int, n_params: Int, n_arrays: Int, n_outputs: Int, devices: Int,
                                         modes: Int, flags: Int) raises -> Int:
    var slot = _stand_in()
    if function < 0 or function >= len(slot[].table.functions):
        return _bad_function(function, len(slot[].table.functions))
    ref f = slot[].table.functions[function]
    _put_if(n_params, 0)
    _put_if(n_arrays, len(f.array_names))
    _put_if(n_outputs, len(f.outputs))
    _put_if(devices, 1 << H_DEVICE_CPU)
    _put_if(modes, (1 << H_MODE_IDENTICAL) | (1 << H_MODE_FAST))
    _put_if(flags, 0)
    return CAPI_OK


def _raising_mojolearn_function_array(function: Int, index: Int, name_buf: Int, cap: Int, dtypes: Int, rank: Int,
                                      optional: Int) raises -> Int:
    var slot = _stand_in()
    if function < 0 or function >= len(slot[].table.functions):
        return _bad_function(function, len(slot[].table.functions))
    ref f = slot[].table.functions[function]
    if index < 0 or index >= len(f.array_names):
        return _fail(CAPI_ARGUMENTS, "mojolearn_function_array: index " + String(index) + " is not an array of "
            + f.path)
    _put_if(dtypes, 0x7FFFFFFF)
    _put_if(rank, H_FUNCTION_RANK_ANY)
    _put_if(optional, 1 if f.array_optional[index] else 0)
    if name_buf != 0 and cap > f.array_names[index].byte_length():
        _ = _text_out("mojolearn_function_array", f.array_names[index], name_buf, cap, 0)
    return CAPI_OK


def _raising_mojolearn_function_output(function: Int, index: Int, name_buf: Int, cap: Int, length: Int, kind: Int,
                                       dtype: Int, rank: Int) raises -> Int:
    var slot = _stand_in()
    if function < 0 or function >= len(slot[].table.functions):
        return _bad_function(function, len(slot[].table.functions))
    ref f = slot[].table.functions[function]
    if index < 0 or index >= len(f.outputs):
        return _fail(CAPI_ARGUMENTS, "mojolearn_function_output: index " + String(index) + " is not an output of "
            + f.path)
    ref o = f.outputs[index]
    _put_if(kind, o.kind)
    _put_if(dtype, o.dtype)
    _put_if(rank, o.rank)
    return _text_out("mojolearn_function_output", o.name, name_buf, cap, length)


def _size_outputs(f: _Function, dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int, dst_forms: Int):
    """Each output's size and form: dst_ranks / dst_dtypes / dst_forms one word each, dst_shapes 8 each."""
    for k in range(len(f.outputs)):  # small-loop(the outputs of one function)
        ref o = f.outputs[k]
        if dst_ranks != 0:
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_ranks)[k] = Int64(o.rank)
        if dst_dtypes != 0:
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_dtypes)[k] = Int64(o.dtype)
        if dst_forms != 0:
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_forms)[k] = Int64(o.form)
        if dst_shapes != 0:
            var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_shapes)
            for a in range(8):  # small-loop(eight words per output)
                var e = 0
                if a == 0 and o.rank > 0:
                    e = o.e0
                elif a == 1 and o.rank > 1:
                    e = o.e1
                s[8 * k + a] = Int64(e)


def _raising_mojolearn_function_outputs(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int,
                                        texts: Int, tuples: Int, handles: Int, n_arrays: Int, array_keys: Int,
                                        ranks: Int, shapes: Int, dst_ranks: Int, dst_shapes: Int,
                                        dst_dtypes: Int) raises -> Int:
    var slot = _stand_in()
    if function < 0 or function >= len(slot[].table.functions):
        return _bad_function(function, len(slot[].table.functions))
    if dst_ranks == 0 or dst_shapes == 0 or dst_dtypes == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_function_outputs: dst_ranks, dst_shapes and dst_dtypes must not be "
            + "NULL")
    _size_outputs(slot[].table.functions[function], dst_ranks, dst_shapes, dst_dtypes, 0)
    return CAPI_OK


def _raising_mojolearn_function_output_dtypes(function: Int, n_arrays: Int, array_keys: Int, array_dtypes: Int,
                                              n_dst: Int, dst_dtypes: Int) raises -> Int:
    var slot = _stand_in()
    if function < 0 or function >= len(slot[].table.functions):
        return _bad_function(function, len(slot[].table.functions))
    return CAPI_OK


def _sizing_array(key: String, data: Int, rank: Int, shape: Int, word: Int) -> String:
    """One array of a sizing call as stub.form records it, read as the core reads it (lane w691, ABI 17: the sizing
    call takes the arrays' addresses, capi `dlpack_lower_sizing`): its key, rank, extents and ELEMENT dtype, a strided
    descriptor's own (its word 1, "strided=1" for the layout bit; was the adapter's copy of the word), a direct-form
    DLPack tensor's from its description ("layout=dlpack", its rank and extents the tensor's; "refused" when the core
    would refuse it). Nothing of the elements is read."""
    var line = "array " + key
    if word >= 0 and (word & H_LAYOUT_DLPACK) != 0 and data != 0:
        var desc = List[Int64](length=26, fill=Int64(0))
        var at = Int(desc.unsafe_ptr())
        var rc = 1
        try:
            rc = _stand_in_describe(data, word & H_DLPACK_VERSIONED, at, at + 22 * 8)
        except:
            rc = 1
        if rc != 0:
            return line + " layout=dlpack refused\n"
        var r = Int(desc[24])
        line += " layout=dlpack" + _shape_text(_rank8(r), _extents(at + 6 * 8, r)) + " dtype="
        line += _dtype_word_name(Int(desc[1])) + "\n"
        _ = desc^  # (named after the description's last read)
        return line^
    var strided = word >= 0 and (word & H_LAYOUT_STRIDED) != 0
    var element = _word(data, 1) if strided and data != 0 else word
    line += _shape_text(_rank8(rank), _extents(shape, rank)) + " dtype="
    line += (_dtype_word_name(element & 255) if element >= 0 else String("NONE"))
    return line + (" strided=1" if strided else "") + "\n"


@export
def mojolearn_function_call_form(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                                 tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
                                 shapes: Int, array_dtypes: Int, dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int,
                                 dst_forms: Int) abi("C") -> Int:
    """THE SIZING CALL: recorded (stub.form: "form <path>", then per array `_sizing_array`: lane w691, the call takes
    the arrays' addresses and reads each as the core does), then each output's size and form."""
    try:
        var slot = _stand_in()
        if function < 0 or function >= len(slot[].table.functions):
            return _bad_function(function, len(slot[].table.functions))
        ref f = slot[].table.functions[function]
        if f.keep_form:
            var record = "form " + f.path + "\n"
            for i in range(n_arrays):  # small-loop(the arrays of one sizing call)
                var key = _c_text(_word(array_keys, i)) if array_keys != 0 and _word(array_keys, i) != 0 else String("")
                record += _sizing_array(key, _word(arrays, i) if arrays != 0 else 0,
                                        _word(ranks, i) if ranks != 0 else 0, _word(shapes, i) if shapes != 0 else 0,
                                        _word(array_dtypes, i) if array_dtypes != 0 else -1)
            _keep(_FORM, record)
        if len(f.outputs) > 0 and (dst_ranks == 0 or dst_shapes == 0 or dst_dtypes == 0 or dst_forms == 0):
            return _fail(CAPI_ARGUMENTS, "mojolearn_function_call_form: dst_ranks, dst_shapes, dst_dtypes and dst_forms "
                + "must not be NULL")
        _size_outputs(f, dst_ranks, dst_shapes, dst_dtypes, dst_forms)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


def _refusal_of(n: Int, keys: Int, numbers: Int, integers: Int, texts: Int) raises -> String:
    """stub.refuse's words: the class word of its TEXT value `kind` (the canned default without one; "" a text with no
    class word), the field line when `field` is true, the two problem lines when `problems` is true."""
    var k = _find_key(n, keys, String("kind"))
    var word = _c_text(_word(texts, k)) if k >= 0 and texts != 0 and _word(texts, k) != 0 else _words(
        "refuse_default_kind")
    var tail = _words("refuse_field_line") if _truthy(_find_key(n, keys, String("field")), numbers, integers) else String("")
    var ptail = _words("refuse_problem_lines") if _truthy(_find_key(n, keys, String("problems")), numbers,
                                                          integers) else String("")
    if word.byte_length() == 0:
        return _words("refuse_no_word") + tail + ptail
    return _words("refuse_with_word").replace("{kind}", word) + tail + ptail


def _sized_bytes(slot: _SlotPtr, path: String, output: String, n: Int, keys: Int, texts: Int, n_arrays: Int,
                 array_keys: Int, ranks: Int, shapes: Int) -> Int:
    """The bytes a sized answer of `path`'s `output` holds for this call (canned.json "sized_answers"), or -1."""
    for s in range(len(slot[].table.sized)):  # small-loop(the sized answers: one or two)
        ref rule = slot[].table.sized[s]
        if rule.path != path or rule.output != output:
            continue
        var count = 0
        for i in range(n_arrays):  # small-loop(the arrays of one call)
            if array_keys != 0 and _word(array_keys, i) != 0 and _c_text(_word(array_keys, i)) == rule.array:
                var rank = _word(ranks, i) if ranks != 0 else 0
                count = _count(_extents(_word(shapes, i) if shapes != 0 else 0, rank), _rank8(rank))
        var at = _find_key(n, keys, rule.value)
        var word = _c_text(_word(texts, at)) if at >= 0 and texts != 0 and _word(texts, at) != 0 else String("")
        for w in range(len(rule.words)):  # small-loop(the dtype words of one rule)
            if rule.words[w] == word:
                return count * rule.widths[w]
        return count * 8
    return -1


def _scalar_of(o: _Output, mut made: Int) raises -> Float64:
    """A scalar output's value: its canned number, a counter, or a new state's handle (made: its exact word)."""
    if o.scalar_word.byte_length() == 0:
        return o.scalar_number
    if o.scalar_word == "counter:live":
        return Float64(stub_live_states())
    if o.scalar_word == "counter:double_frees":
        return Float64(stub_double_frees())
    if o.scalar_word == "counter:lends":
        return Float64(_lend_counts(False))
    if o.scalar_word == "counter:lend_releases":
        return Float64(_lend_counts(True))
    if o.scalar_word == "absent:":
        # an ABSENT scalar: NaN in `values`, as the core leaves it, and 0 in the RESULT's "@present" (canned.json)
        return bitcast[DType.float64](UInt64(0x7FF8000000000000))  # (the quiet NaN)
    var high = o.scalar_word.startswith("high_state:")
    var cls = String(o.scalar_word[byte=o.scalar_word.find(":") + 1:])
    var handle = _state_new(cls, high)
    if handle == 0:
        raise Error(_words("state_table_full"))
    if high:
        made = handle
    return Float64(handle)  # (inexact above 2^53: another handle, never live)


@export
def mojolearn_function_call(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                            tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
                            shapes: Int, dtypes: Int, n_dst: Int, dsts: Int, dst_ranks: Int, dst_shapes: Int,
                            dst_dtypes: Int, values: Int, n_values: Int, result: Int) abi("C") -> Int:
    """A call: recorded ("function <path>", one "array" line per array, one "value" line per value), then its scalars
    into `values`, its DST outputs written 1, 2, .. (a DST output given no dst kept in the RESULT the same way), and
    its RESULT answered by the function's canned rule, minted in the core's store."""
    try:
        var slot = _stand_in()
        if function < 0 or function >= len(slot[].table.functions):
            return _bad_function(function, len(slot[].table.functions))
        ref f = slot[].table.functions[function]
        _put_if(result, 0)
        if n > 0 and kinds == 0:
            return _fail(CAPI_ARGUMENTS, "mojolearn_function_call: kinds must not be NULL with n " + String(n))
        if n_arrays > 0 and (arrays == 0 or ranks == 0 or dtypes == 0):
            return _fail(CAPI_ARGUMENTS, "mojolearn_function_call: arrays, ranks and dtypes must not be NULL with "
                + "n_arrays " + String(n_arrays))
        var record = "function " + f.path + "\n"
        for i in range(n_arrays):  # small-loop(the arrays of one call)
            var key = _c_text(_word(array_keys, i)) if array_keys != 0 and _word(array_keys, i) != 0 else String("")
            var rank = _word(ranks, i)
            var shape_at = _word(shapes, i) if shapes != 0 else 0
            record += _describe_array(key, _word(arrays, i), rank, _extents(shape_at, rank), _word(dtypes, i))
        for i in range(n):  # small-loop(the values of one call)
            record += _describe_value(i, keys, kinds, numbers, integers, texts, tuples, handles)
        if f.keep_record:
            _keep(_LAST, record)
        if f.schema or not f.path.startswith("stub."):
            # (a schema function's call is kept for stub.last too, as an estimator call is; the stub's own are not)
            _keep(_MEMBER, record)
        var made = 0
        var at = 0
        for k in range(len(f.outputs)):  # small-loop(the outputs of one function)
            ref o = f.outputs[k]
            if o.form == H_CALL_FORM_SCALAR:
                if values != 0 and at < n_values:
                    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=values)[at] = _scalar_of(o, made)
                at += 1
                continue
            if o.form != H_CALL_FORM_DST or k >= n_dst or dsts == 0 or _word(dsts, k) == 0:
                continue
            var want = o.e0 * (o.e1 if o.rank == 2 else 1)
            var have = want
            if dst_ranks != 0 and dst_shapes != 0 and _word(dst_shapes, k) != 0:
                have = 1
                for a in range(_word(dst_ranks, k)):  # small-loop(the dst's axes)
                    have *= _word(_word(dst_shapes, k), a)
            if have != want:
                return _fail(CAPI_REFUSED, "ValueError: " + f.path + "() out= for '" + o.name + "' holds "
                    + String(have) + " elements; this output has " + String(want))
            var dt = (_word(dst_dtypes, k) & 255) if dst_dtypes != 0 else o.dtype
            var column = dst_dtypes != 0 and (_word(dst_dtypes, k) & H_LAYOUT_COLUMN_MAJOR) != 0 and o.rank == 2
            try:
                _write_counting(_word(dsts, k), dt, o.e0, o.e1 if o.rank == 2 else 1, column)
            except:
                return _fail(CAPI_REFUSED, "TypeError: " + f.path + "(): output '" + o.name + "' is not written as dtype "
                    + String(dt))
        var fields = List[ResultArray]()
        if f.answer == "record":
            fields.append(_text_field(String("call"), record))
        elif f.answer == "slot:member":
            fields.append(_text_field(String("call"), _kept(_MEMBER)))
        elif f.answer == "slot:form":
            fields.append(_text_field(String("call"), _kept(_FORM)))
        elif f.answer == "slot:made":
            fields.append(_text_field(String("call"), _kept(_MADE)))
        elif f.answer == "refuse":
            return _fail(CAPI_REFUSED, _refusal_of(n, keys, numbers, integers, texts))
        elif f.answer == "canned":
            fields = _group(f.path)
        elif f.answer.startswith("refuse_unless_false:"):
            # "refuse_unless_false:<key>:<word>": refused in the canned word <word> (a refusal with its field lines)
            # unless the call's value <key> is given and false, then the canned group (ops.gradcheck's
            # raise_exception: its GradcheckError, or its answer)
            var parts = f.answer.split(":")
            var at = _find_key(n, keys, String(parts[1]))
            if at < 0 or _truthy(at, numbers, integers):
                return _fail(CAPI_REFUSED, _words(String(parts[2])))
            fields = _group(f.path)
        elif f.answer == "schema":
            # a schema function: each RESULT output its canned 1, 2, .. of its declared dtype at its answer rank; a
            # TEXT output the canned texts; a sparse output the canned dotted CSR fields
            for k in range(len(f.outputs)):  # small-loop(the outputs of one function)
                ref o = f.outputs[k]
                if o.form != H_CALL_FORM_RESULT:
                    continue
                if o.sparse:
                    var parts = _group(String("sparse_default"))
                    for p in range(len(parts)):  # small-loop(the four CSR fields)
                        parts[p].name = o.name + parts[p].name
                        fields.append(parts[p].copy())
                    continue
                if o.dtype == H_DTYPE_TEXT:
                    var texts_default = _group(String("text_default"))
                    for p in range(len(texts_default)):  # small-loop(one canned text field)
                        texts_default[p].name = o.name.copy()
                        fields.append(texts_default[p].copy())
                    continue
                var sized = _sized_bytes(slot, f.path, o.name, n, keys, texts, n_arrays, array_keys, ranks, shapes)
                if sized >= 0:
                    var e = List[Int](length=1, fill=sized)
                    fields.append(result_shaped(o.name.copy(), H_DTYPE_U8, e, List[UInt8](length=sized, fill=UInt8(0))))
                    continue
                var shape = List[Int](length=o.answer_rank if o.answer_rank == 2 else 1, fill=2)
                fields.append(_counting_field(o.name.copy(), o.dtype, shape^))
        if made != 0:
            # the new handle's EXACT int64 word, as the core keeps a handle output in the RESULT
            fields.append(_scalar_field(String("model"), H_DTYPE_I64, _i64_bytes(made)))
        for k in range(len(f.outputs)):  # small-loop(the outputs of one function)
            ref o = f.outputs[k]
            if o.form != H_CALL_FORM_DST or (k < n_dst and dsts != 0 and _word(dsts, k) != 0):
                continue
            # a DST output given no dst is KEPT IN THE RESULT (the header: "dsts[k] NULL: kept in the RESULT")
            var shape = List[Int]()
            if o.rank > 0:
                shape.append(o.e0)
            if o.rank > 1:
                shape.append(o.e1)
            fields.append(_counting_field(o.name.copy(), o.dtype, shape^))
        _mint(function, fields^, result)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


# @stand-in-generated-tables (tools/ops/gen_stand_in.py appends the tables, the name tables and the refusing exports)
