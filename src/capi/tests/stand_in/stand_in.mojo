# SPDX-License-Identifier: Apache-2.0
"""THE FORMS TEST'S STAND-IN LIBRARY IN MOJO: A MEASURING PROTOTYPE (not the rewrite).

What it is for. Andrew's decision (2026-12-14): the library the nine forms tests load in place of the real one
(`tools/ops/adapter_forms.sh`; today the hand-written C file src/capi/tests/stub/mojolearn_stub.c) is written once in
Mojo, as its own small library exporting the same C functions, and it REUSES the core's code instead of copying it.
Before that rewrite is made, this file is built alone (tools/ops/stand_in_build.sh) to measure its compile time, its
peak memory, the size of the library and its import closure. Nothing of the existing stub or the forms tests is changed.

What it imports from the core, and nothing else:
  * the RESULT store (core/result_store.mojo): every RESULT this library answers is minted, read, converted and freed
    by the core's own store, so the RESULT readers below are the C library's thin shells over the same calls;
  * the refusal rule: capi/capi_error.mojo `capi_error_set` (the default class word) over core/last_error.mojo (the
    per-thread slot), and core/refusal_fields.mojo `refusal_message` for the refusal-as-RESULT reader;
  * the handshake words: capi/capi_abi.mojo CAPI_ABI_VERSION and core/member_schema_hash.mojo SCHEMA_HASH (the values
    the header's MOJOLEARN_CORE_ABI_VERSION and MOJOLEARN_SCHEMA_HASH carry).
It computes nothing, needs no GPU and runs no machine learning: it records what it was given and answers canned values.

What it exports (the real names and argument lists of src/capi/mojolearn_core.h), enough for one round trip:
  mojolearn_core_abi_version, mojolearn_core_schema_hash, mojolearn_core_version ("0.0.0+stub"),
  mojolearn_core_column (CPU, CPU, identical), mojolearn_core_last_error, mojolearn_core_last_error_result;
  mojolearn_estimator_new_named (any class name: a canned state; a TEXT value "refuse" refuses, no state made),
  mojolearn_member_free (a handle not live is answered 0 and counted);
  mojolearn_function_count / _name / _find / _describe / _array / _output and mojolearn_function_call for ONE function,
  "stub.echo" (arrays a, b, optional; output "call", TEXT rank 0: the record of the call);
  mojolearn_result_get / _shape / _count / _name / _form / _free;
  stub_last_call (the record, text buffer protocol), stub_live_states, stub_double_frees (not header functions: the
  forms tests reach them by name, as they reach the C stub's).

The record of a call keeps the C stub's grammar ("function <path>", then "array <key> dtype=<NAME> layout=<C|F>
rank=<r> shape=<e0>x<e1> sum=<s> first=<v> row0=<v>,..", then "value <key> kind=<NAME> .."). In this prototype:
dense arrays (C or F order, every dtype, TEXT arrays) and values of kind INT, FLOAT, BOOL, TEXT and NONE are recorded;
a strided, sparse, table or device array and any other value kind are refused with a NotImplementedError naming it.
Numbers are written as C's "%.17g" writes them for integral values below 2^53 (the sent data of the forms tests:
1, 2, 3 with sum 6); any other value is written in Mojo's shortest round-trip form, which differs from "%.17g" for most
non-integers (0.1 is "0.1", "%.17g" writes 0.10000000000000001). The rewrite needs an exact "%.17g" (Mojo has no
printf: a 17-significant-digit writer of the exact binary value) or a changed record grammar in the nine tests.

Refusals follow the core's rule (capi_error_set): a text that names no class word is recorded with "ValueError: " in
front, as the real library records it (the C stub stores some such texts with no class word).
"""
from std.memory import bitcast
from core.result_store import (
    ResultArray, ResultNesting, result_mint, result_at, result_field, result_copy,
    result_copy_planes, result_release_states, RESULT_LAYOUT_STRIDED,
)
from core.result_array import RESULT_DTYPE_TEXT
from core.member_abi import MEMBER_COLS_ZERO_WIDTH
from core.last_error import last_error_get
from core.refusal_fields import refusal_message
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.member_schema_hash import SCHEMA_HASH
from capi.capi_abi import CAPI_ABI_VERSION, CAPI_OK, CAPI_REFUSED, CAPI_ARGUMENTS, CAPI_DTYPE_NONE
from capi.capi_error import capi_error_set

# ---- the header's words this file reads (src/capi/mojolearn_core.h)

comptime _DTYPE_F32 = 0
comptime _DTYPE_F64 = 1
comptime _DTYPE_I32 = 2
comptime _DTYPE_I64 = 3
comptime _DTYPE_U8 = 4
comptime _DTYPE_TEXT = 5
comptime _DTYPE_F16 = 6
comptime _DTYPE_BF16 = 7
comptime _DTYPE_U32 = 9
comptime _DTYPE_I8 = 10
comptime _DTYPE_C64 = 11
comptime _DTYPE_C128 = 12
comptime _DTYPE_ESTIMATOR = 13
comptime _DTYPE_NONE = 14
comptime _DTYPE_DATETIME_NS = 15
comptime _DTYPE_BOOL = 16
comptime _DTYPE_I16 = 17
comptime _DTYPE_U16 = 18
comptime _DTYPE_U64 = 19
comptime _DTYPE_DATETIME = 20
comptime _DTYPE_DATETIME_F64 = 21
comptime _DTYPE_BOOL32 = 22
comptime _DTYPE_TIMEDELTA = 23

comptime _LAYOUT_COLUMN_MAJOR = 256
comptime _ARRAY_INOUT = 512
comptime _LAYOUT_SPARSE = 1024
comptime _LAYOUT_STRIDED = 2048
comptime _X_TABLE = 8192
comptime _LAYOUT_DEVICE = 16384

comptime _VALUE_INT = 0
comptime _VALUE_FLOAT = 1
comptime _VALUE_BOOL = 2
comptime _VALUE_TEXT = 3
comptime _VALUE_NONE = 4
# the flag bits a value kind word may carry (STRIDED 64, BOOLS 128, LENT 256, BASE1 512, UNTYPED 1024)
comptime _KIND_FLAGS = 64 | 128 | 256 | 512 | 1024

comptime _DEVICE_CPU = 1
comptime _VENDOR_CPU = 0
comptime _MODE_IDENTICAL = 1
comptime _MODE_FAST = 0
comptime _OUTPUT_KIND_DATA = 2
comptime _FUNCTION_RANK_ANY = 13
comptime _RANK_MAX = 8  # a RESULT field's axes (mojolearn_result_shape writes 8 words)

comptime _VERSION = "0.0.0+stub"
comptime _FAMILY = 0  # the stand-in's one family
comptime _ECHO = 0  # the id of "stub.echo", the one function of this prototype
comptime _ECHO_PATH = "stub.echo"
comptime _STATES = 1024


# ---- the stand-in's own process state: the record of the last call and the state table


struct _StandIn(Defaultable, Movable):
    """The record of the last call, the live states (slot -> generation, 0 when free) and the frees of a handle that
    was not live. One lock word (core/shared_slot.mojo); every reader and writer takes it."""
    var lock: List[Int64]
    var last: String
    var generations: List[Int]
    var live: List[Bool]
    var double_frees: Int

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.last = String("")
        self.generations = List[Int](length=_STATES, fill=0)
        self.live = List[Bool](length=_STATES, fill=False)
        self.double_frees = 0


comptime _SLOT = SharedSlot[_StandIn, "MojolearnStandInFormsV1", 1]


def _lock_word(slot: UnsafePointer[_StandIn, MutUntrackedOrigin]) -> MutPointer[Int64, MutUntrackedOrigin]:
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())


def _keep_last(record: String) raises:
    var slot = _SLOT.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    slot[].last = record.copy()
    shared_slot_unlock(word)


def _read_last() raises -> String:
    var slot = _SLOT.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var text = slot[].last.copy()
    shared_slot_unlock(word)
    return text^


def _state_new() raises -> Int:
    """A new state's handle, (generation << 32) | (slot + 1): above 2^32, never a RESULT handle (bit 62 clear). 0 when
    the table is full."""
    var slot = _SLOT.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var handle = 0
    for s in range(_STATES):  # small-loop(the stand-in's state slots, once per construction)
        if not slot[].live[s]:
            var gen = (slot[].generations[s] + 1) & 0x3FFFFF
            if gen == 0:
                gen = 1
            slot[].generations[s] = gen
            slot[].live[s] = True
            handle = gen * 4294967296 + s + 1
            break
    shared_slot_unlock(word)
    return handle


def _state_free(handle: Int) raises:
    """Free `handle` once; a handle that is not live (freed before, or never made) is counted."""
    var slot = _SLOT.get_or_create_ptr()
    var word = _lock_word(slot)
    shared_slot_lock(word)
    var s = handle % 4294967296 - 1
    var gen = handle // 4294967296
    if handle > 0 and s >= 0 and s < _STATES and slot[].live[s] and slot[].generations[s] == gen:
        slot[].live[s] = False
    else:
        slot[].double_frees += 1
    shared_slot_unlock(word)


# ---- small helpers: the caller's words, texts and the text buffer protocol


def _fail(rc: Int, var text: String) -> Int:
    """Keep `text` as this thread's refusal by the core's rule (capi/capi_error.mojo) and answer `rc`."""
    capi_error_set(text^)
    return rc


def _put(address: Int, value: Int):
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[] = Int64(value)


def _word(address: Int, index: Int) -> Int:
    """Word `index` of the caller's int64 (or pointer) array at `address`."""
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[index])


def _c_text(address: Int) -> String:
    """The NUL-terminated UTF-8 text at `address`, copied once ("" for NULL)."""
    var bytes = List[UInt8]()
    if address == 0:
        return String("")
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var i = 0
    while src[i] != 0:  # small-loop(the bytes of one name or text value)
        bytes.append(src[i])
        i += 1
    var text = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)
    return text^


def _text_out(what: String, text: String, buf: Int, cap: Int, length: Int) -> Int:
    """THE TEXT BUFFER PROTOCOL of the header: *length first; buf NULL asks the length; a short buffer refused and
    nothing written."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    if length != 0:
        _put(length, n)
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


def _escaped(text: String) -> String:
    """A text value as the record shows it: printable ASCII as is, '\\', '|' and any other byte as \\xNN."""
    var out = String("")
    var bytes = text.as_bytes()
    for k in range(len(bytes)):  # small-loop(the bytes of one recorded text)
        var c = Int(bytes[k])
        if c >= 0x20 and c < 0x7F and c != 0x5C and c != 0x7C:
            out += chr(c)
        else:
            out += "\\x" + _hex_digit(c >> 4) + _hex_digit(c & 15)
    return out^


def _hex_digit(v: Int) -> String:
    return chr(48 + v) if v < 10 else chr(87 + v)


def _hex16(bits: UInt64) -> String:
    """The 16 lower-case hex digits of a 64-bit word (C's "%016llx")."""
    var out = String("")
    for k in range(16):  # small-loop(16 nibbles)
        out += _hex_digit(Int((bits >> UInt64(60 - 4 * k)) & UInt64(15)))
    return out^


def _number(v: Float64) -> String:
    """`v` as C's "%.17g" writes it, for an integral value below 2^53 (-0.0 is "-0"); any other value in Mojo's
    shortest round-trip form (the module note: the rewrite needs an exact "%.17g" here)."""
    if v == v and v >= -9007199254740992.0 and v <= 9007199254740992.0:
        var k = Int(v)
        if Float64(k) == v:
            if k == 0 and bitcast[DType.uint64](v) != UInt64(0):
                return String("-0")
            return String(k)
    return String(v)


# ---- the record of a call


def _dtype_name(d: Int) -> String:
    if d == _DTYPE_F32:
        return "F32"
    if d == _DTYPE_F64:
        return "F64"
    if d == _DTYPE_I32:
        return "I32"
    if d == _DTYPE_I64:
        return "I64"
    if d == _DTYPE_U8:
        return "U8"
    if d == _DTYPE_TEXT:
        return "TEXT"
    if d == _DTYPE_F16:
        return "F16"
    if d == _DTYPE_BF16:
        return "BF16"
    if d == _DTYPE_U32:
        return "U32"
    if d == _DTYPE_I8:
        return "I8"
    if d == _DTYPE_C64:
        return "C64"
    if d == _DTYPE_C128:
        return "C128"
    if d == _DTYPE_ESTIMATOR:
        return "ESTIMATOR"
    if d == _DTYPE_NONE:
        return "NONE"
    if d == _DTYPE_DATETIME_NS:
        return "DATETIME_NS"
    if d == _DTYPE_BOOL:
        return "BOOL"
    if d == _DTYPE_I16:
        return "I16"
    if d == _DTYPE_U16:
        return "U16"
    if d == _DTYPE_U64:
        return "U64"
    if d == _DTYPE_DATETIME:
        return "DATETIME"
    if d == _DTYPE_DATETIME_F64:
        return "DATETIME_F64"
    if d == _DTYPE_BOOL32:
        return "BOOL32"
    if d == _DTYPE_TIMEDELTA:
        return "TIMEDELTA"
    return "UNKNOWN"


def _elem_bytes(d: Int) -> Int:
    """The bytes of one element (TEXT counts bytes; ESTIMATOR and NONE have none), as the C stub's table."""
    if d == _DTYPE_U8 or d == _DTYPE_TEXT or d == _DTYPE_I8 or d == _DTYPE_BOOL:
        return 1
    if d == _DTYPE_F16 or d == _DTYPE_BF16 or d == _DTYPE_I16 or d == _DTYPE_U16:
        return 2
    if d == _DTYPE_F32 or d == _DTYPE_I32 or d == _DTYPE_U32 or d == _DTYPE_BOOL32:
        return 4
    if (d == _DTYPE_F64 or d == _DTYPE_I64 or d == _DTYPE_C64 or d == _DTYPE_DATETIME_NS or d == _DTYPE_U64
            or d == _DTYPE_DATETIME or d == _DTYPE_DATETIME_F64 or d == _DTYPE_TIMEDELTA):
        return 8
    if d == _DTYPE_C128:
        return 16
    return 0


def _elem_value(p: Int, d: Int) -> Float64:
    """The element at address `p` as a double (a complex element: its real part)."""
    if d == _DTYPE_F32 or d == _DTYPE_C64:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == _DTYPE_F64 or d == _DTYPE_C128 or d == _DTYPE_DATETIME_F64:
        return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=p)[]
    if d == _DTYPE_I32 or d == _DTYPE_BOOL32:
        return Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=p)[])
    if (d == _DTYPE_I64 or d == _DTYPE_DATETIME_NS or d == _DTYPE_DATETIME or d == _DTYPE_TIMEDELTA
            or d == _DTYPE_ESTIMATOR):
        return Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == _DTYPE_U8 or d == _DTYPE_BOOL:
        return Float64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == _DTYPE_I8:
        return Float64(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == _DTYPE_I16:
        return Float64(MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == _DTYPE_U16:
        return Float64(MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == _DTYPE_U32:
        return Float64(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == _DTYPE_U64:
        return Float64(MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=p)[])
    if d == _DTYPE_F16:
        var h = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=p)[]
        return bitcast[DType.float16](h).cast[DType.float64]()
    if d == _DTYPE_BF16:
        var h = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=p)[]
        return bitcast[DType.bfloat16](h).cast[DType.float64]()
    var zero = Float64(0.0)
    return zero / zero  # NaN: no element value


def _dense_offset(coord: List[Int], ext: List[Int], rank: Int, column_major: Bool, item: Int) -> Int:
    """The element's byte offset in an array laid out C (row-major) or F (column-major, rank 2 only)."""
    var off = 0
    if column_major and rank == 2:
        off = coord[1] * ext[0] + coord[0]
    else:
        for a in range(rank):  # small-loop(the array's axes: at most 8)
            off = off * ext[a] + coord[a]
    return off * item


def _summary(data: Int, dtype: Int, rank: Int, ext: List[Int], column_major: Bool) -> String:
    """The record's summary of one dense array: ' sum=<s> first=<v>' and, for rank 2, ' row0=<v>,<v>,..'."""
    var item = _elem_bytes(dtype)
    if data == 0 or item == 0 or dtype == _DTYPE_TEXT:
        return String("")
    var count = 1
    for a in range(rank):  # small-loop(the axes)
        count *= ext[a]
    var total = Float64(0.0)
    var coord = List[Int](length=8, fill=0)
    for i in range(count):  # small-loop(the elements of one recorded array: the forms tests send a handful)
        var rem = i
        var a = rank - 1
        while a >= 0:  # small-loop(the axes)
            coord[a] = rem % ext[a]
            rem //= ext[a]
            a -= 1
        total += _elem_value(data + _dense_offset(coord, ext, rank, column_major, item), dtype)
    var out = " sum=" + _number(total)
    if count > 0:
        out += " first=" + _number(_elem_value(data, dtype))
    if rank == 2 and count > 0:
        out += " row0="
        for j in range(ext[1]):  # small-loop(the first row's columns)
            var c = List[Int](length=2, fill=0)
            c[1] = j
            if j > 0:
                out += ","
            out += _number(_elem_value(data + _dense_offset(c, ext, 2, column_major, item), dtype))
    return out^


def _describe_array(key: String, data: Int, rank: Int, shape: Int, dtype_word: Int) raises -> String:
    """One array of a call as the record shows it ("array <key> ..."), its dtype word read as the header defines it.
    Dense arrays only in this prototype."""
    var out = "array " + key
    if data == 0 and rank == 0:
        return out + " none\n"
    if (dtype_word & (_LAYOUT_STRIDED | _LAYOUT_SPARSE | _X_TABLE | _LAYOUT_DEVICE)) != 0:
        raise Error("NotImplementedError: the stand-in prototype records dense arrays only; array '" + key
            + "' has dtype word " + String(dtype_word))
    var column_major = (dtype_word & _LAYOUT_COLUMN_MAJOR) != 0
    var dtype = dtype_word & 255
    var r = 0 if rank < 0 else (8 if rank > 8 else rank)
    var ext = List[Int](length=8, fill=0)
    for a in range(r):  # small-loop(the axes)
        ext[a] = _word(shape, a) if shape != 0 else 0
    out += " dtype=" + _dtype_name(dtype) + " layout=" + ("F" if column_major else "C")
    out += " rank=" + String(r) + " shape="
    for a in range(r):  # small-loop(the axes)
        if a > 0:
            out += "x"
        out += String(ext[a])
    if (dtype_word & _ARRAY_INOUT) != 0:
        out += " inout=1"
    if dtype == _DTYPE_TEXT:
        out += " texts="
        var count = ext[0] if r >= 1 else 1
        var p = data
        for i in range(count):  # small-loop(the texts of one TEXT array)
            if p == 0:
                break
            var text = _c_text(p)
            if i > 0:
                out += "|"
            out += _escaped(text)
            p += text.byte_length() + 1
    else:
        out += _summary(data, dtype, r, ext, column_major)
    return out + "\n"


def _kind_name(k: Int) -> String:
    if k == _VALUE_INT:
        return "INT"
    if k == _VALUE_FLOAT:
        return "FLOAT"
    if k == _VALUE_BOOL:
        return "BOOL"
    if k == _VALUE_TEXT:
        return "TEXT"
    if k == _VALUE_NONE:
        return "NONE"
    return "UNKNOWN"


def _describe_value(i: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int) raises -> String:
    """One named value as the record shows it ("value <key> kind=<NAME> .."). INT, FLOAT, BOOL, TEXT and NONE only in
    this prototype."""
    var word = _word(kinds, i)
    var flags = word & _KIND_FLAGS
    var kind = word & ~_KIND_FLAGS
    var key = _c_text(_word(keys, i)) if keys != 0 else String("")
    if kind > _VALUE_NONE:
        raise Error("NotImplementedError: the stand-in prototype records values of kind INT, FLOAT, BOOL, TEXT and "
            + "NONE only; value '" + key + "' has kind " + String(kind))
    var out = "value " + key + " kind=" + _kind_name(kind)
    if flags != 0:
        out += " flags=" + String(flags)
    var number = Float64(0.0)
    if numbers != 0:
        number = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=numbers)[i]
    if kind == _VALUE_INT:
        out += " integer=" + String(_word(integers, i) if integers != 0 else Int(number))
    elif kind == _VALUE_FLOAT or kind == _VALUE_BOOL:
        # the number and its 64 bits (a NaN's payload and sign, -0.0)
        out += " number=" + _number(number) + " bits=" + _hex16(bitcast[DType.uint64](number))
    elif kind == _VALUE_TEXT:
        out += " text="
        var at = _word(texts, i) if texts != 0 else 0
        if at != 0:
            out += _escaped(_c_text(at))
    return out + "\n"


def _refusing(n: Int, kinds: Int, texts: Int) -> Int:
    """The index of the first value that asks for a refusal (a TEXT value "refuse"), or -1."""
    if kinds == 0 or texts == 0:
        return -1
    for i in range(n):  # small-loop(the values of one call)
        if (_word(kinds, i) & ~_KIND_FLAGS) == _VALUE_TEXT and _word(texts, i) != 0:
            if _c_text(_word(texts, i)) == "refuse":
                return i
    return -1


def _text_field(var name: String, value: String) -> ResultArray:
    """A rank-0 TEXT field of one value (its UTF-8 bytes and a NUL), the form the core's refusal fields use."""
    var bytes = List[UInt8](capacity=value.byte_length() + 1)
    var src = value.as_bytes()
    for b in range(len(src)):  # small-loop(the bytes of one value)
        bytes.append(src[b])
    bytes.append(UInt8(0))
    return ResultArray(name^, RESULT_DTYPE_TEXT, 0, 1, 0, bytes^)


# ---- info


@export
def mojolearn_core_abi_version() abi("C") -> Int:
    return CAPI_ABI_VERSION


@export
def mojolearn_core_schema_hash() abi("C") -> Int:
    return SCHEMA_HASH


@export
def mojolearn_core_version(buf: Int, cap: Int, length: Int) abi("C") -> Int:
    return _text_out("mojolearn_core_version", String(_VERSION), buf, cap, length)


@export
def mojolearn_core_column(device: Int, vendor: Int, mode: Int) abi("C") -> Int:
    if device != 0:
        _put(device, _DEVICE_CPU)
    if vendor != 0:
        _put(vendor, _VENDOR_CPU)
    if mode != 0:
        _put(mode, _MODE_IDENTICAL)
    return CAPI_OK


@export
def mojolearn_core_last_error(buf: Int, cap: Int) abi("C") -> Int:
    return last_error_get(buf, cap)


@export
def mojolearn_core_last_error_result(result: Int) abi("C") -> Int:
    # A COPY, FOR THIS PROTOTYPE ONLY, of the body of capi/mojolearn_core_capi.mojo `mojolearn_core_last_error_result`
    # (the C root cannot be imported: it imports every family). The rewrite does not carry it: the core refactor in
    # ~/mojolearn-evidence/briefs-20261214/w240-result.md section 3 moves this body into a core module both libraries
    # import, and this export becomes one call.
    if result == 0:
        return CAPI_ARGUMENTS
    _put(result, 0)
    var length = last_error_get(0, 0)
    if length <= 0:
        return CAPI_OK
    var buf = List[UInt8](length=length + 1, fill=UInt8(0))
    _ = last_error_get(Int(buf.unsafe_ptr()), length + 1)
    var text = _c_text(Int(buf.unsafe_ptr()))
    _ = len(buf)  # read through its address above (AGENTS.md part 6)
    try:
        var message = refusal_message(text)
        var kind = String("Error")
        var colon = message.find(": ")
        if colon > 0:
            var word = String(message[byte=0:colon])
            var b = word.as_bytes()
            var ok = b[0] >= 65 and b[0] <= 90
            for i in range(len(b)):  # small-loop(the bytes of the class word)
                var c = b[i]
                ok = ok and ((c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c == 95)
            if ok:
                kind = word^
        var fields = List[ResultArray]()
        fields.append(_text_field(String("kind"), kind))
        fields.append(_text_field(String("message"), message))
        fields.append(_text_field(String("text"), text))
        var nesting = ResultNesting()
        var problems = 0
        var at = text.find("\n@")
        while at >= 0:  # small-loop(the refusal's field lines: a few)
            var end = text.find("\n@", at + 2)
            var line = String(text[byte=at + 2:end]) if end >= 0 else String(text[byte=at + 2:])
            var sep = line.find(": ")
            if sep > 0:
                var name = String(line[byte=0:sep])
                var value = String(line[byte=sep + 2:])
                if name == "problem":
                    var parts = value.split("\t")
                    var base = "problems." + String(problems)
                    for p in range(3):  # small-loop(a problem's name, op and why)
                        var part = String(parts[p]) if p < len(parts) else String("")
                        if p == 1 and part.byte_length() == 0:
                            fields.append(ResultArray(base + "." + String(p), CAPI_DTYPE_NONE, 0, 0, 0, List[UInt8]()))
                        else:
                            fields.append(_text_field(base + "." + String(p), part))
                    nesting.as_tuple(base, 3)
                    problems += 1
                else:
                    fields.append(_text_field(name^, value))
            at = end
        if problems > 0:
            nesting.as_list(String("problems"), problems)
        var reserved = nesting.fields()
        for i in range(len(reserved)):  # small-loop(the three nesting fields)
            fields.append(reserved[i].copy())
        _put(result, result_mint(-1, fields^))
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


# ---- states


@export
def mojolearn_estimator_new_named(name: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                                  tuples: Int, family: Int, state: Int) abi("C") -> Int:
    """Any class name: a canned state of the stand-in's one family, after the record "construct <name>" and one
    "value" line per value. A TEXT value "refuse" refuses the construction and makes no state."""
    if name == 0:
        return _fail(CAPI_REFUSED, "TypeError: mojolearn_estimator_new_named: the estimator name must not be NULL")
    if family == 0 or state == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_new_named: family and state must not be NULL")
    if n > 0 and (keys == 0 or kinds == 0):
        return _fail(CAPI_ARGUMENTS, "mojolearn_estimator_new_named: keys and kinds must not be NULL")
    var cls = _c_text(name)
    try:
        var record = "construct " + cls + "\n"
        for i in range(n):  # small-loop(the values of one construction)
            record += _describe_value(i, keys, kinds, numbers, integers, texts)
        _keep_last(record)
        var bad = _refusing(n, kinds, texts)
        if bad >= 0:
            return _fail(CAPI_REFUSED, "ValueError: " + cls + ": the stub refuses " + _c_text(_word(keys, bad))
                + "='refuse' (a construction refused makes no state)")
        var handle = _state_new()
        if handle == 0:
            return _fail(CAPI_REFUSED, "MemoryError: the stub's state table is full")
        _put(family, _FAMILY)
        _put(state, handle)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_member_free(family: Int, state: Int) abi("C") -> Int:
    """A handle freed twice, or one this library never made, is answered 0 as the core answers it, and counted."""
    _ = family
    if state == 0:
        return CAPI_OK
    try:
        _state_free(state)
    except:
        pass
    return CAPI_OK


@export
def stub_live_states() abi("C") -> Int:
    try:
        var slot = _SLOT.get_or_create_ptr()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var count = 0
        for s in range(_STATES):  # small-loop(the state slots)
            if slot[].live[s]:
                count += 1
        shared_slot_unlock(word)
        return count
    except:
        return -1


@export
def stub_double_frees() abi("C") -> Int:
    try:
        var slot = _SLOT.get_or_create_ptr()
        var word = _lock_word(slot)
        shared_slot_lock(word)
        var count = slot[].double_frees
        shared_slot_unlock(word)
        return count
    except:
        return -1


@export
def stub_last_call(buf: Int, cap: Int, length: Int) abi("C") -> Int:
    """The record of the last call the stand-in took (the text buffer protocol); "" before any."""
    try:
        return _text_out("stub_last_call", _read_last(), buf, cap, length)
    except error:
        return _fail(CAPI_REFUSED, String(error))


# ---- the function directory: one function, "stub.echo"


def _bad_function(function: Int) -> Int:
    return _fail(CAPI_ARGUMENTS, "mojolearn core C API: function " + String(function)
        + " is not a function of this library (0 .. 0)")


@export
def mojolearn_function_count() abi("C") -> Int:
    return 1


@export
def mojolearn_function_name(index: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    if index != _ECHO:
        return _bad_function(index)
    return _text_out("mojolearn_function_name", String(_ECHO_PATH), buf, cap, length)


@export
def mojolearn_function_find(name: Int, function: Int) abi("C") -> Int:
    if name == 0 or function == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_function_find: name and function must not be NULL")
    var path = _c_text(name)
    if path == _ECHO_PATH:
        _put(function, _ECHO)
        return CAPI_OK
    return _fail(CAPI_REFUSED, "NotImplementedError: mojolearn stub library: no function '" + path
        + "' (the stub answers its own stub.* functions and the schema functions the forms test calls)")


@export
def mojolearn_function_describe(function: Int, n_params: Int, n_arrays: Int, n_outputs: Int, devices: Int,
                                modes: Int, flags: Int) abi("C") -> Int:
    if function != _ECHO:
        return _bad_function(function)
    if n_params != 0:
        _put(n_params, 0)
    if n_arrays != 0:
        _put(n_arrays, 2)
    if n_outputs != 0:
        _put(n_outputs, 1)
    if devices != 0:
        _put(devices, 1 << _DEVICE_CPU)
    if modes != 0:
        _put(modes, (1 << _MODE_IDENTICAL) | (1 << _MODE_FAST))
    if flags != 0:
        _put(flags, 0)
    return CAPI_OK


@export
def mojolearn_function_array(function: Int, index: Int, name_buf: Int, cap: Int, dtypes: Int, rank: Int,
                             optional: Int) abi("C") -> Int:
    if function != _ECHO:
        return _bad_function(function)
    if index < 0 or index >= 2:
        return _fail(CAPI_ARGUMENTS, "mojolearn_function_array: index " + String(index) + " is not an array of "
            + String(_ECHO_PATH))
    var name = String("a") if index == 0 else String("b")
    if dtypes != 0:
        _put(dtypes, 0x7FFFFFFF)
    if rank != 0:
        _put(rank, _FUNCTION_RANK_ANY)
    if optional != 0:
        _put(optional, 1)
    if name_buf != 0 and cap > name.byte_length():
        _ = _text_out("mojolearn_function_array", name, name_buf, cap, 0)
    return CAPI_OK


@export
def mojolearn_function_output(function: Int, index: Int, name_buf: Int, cap: Int, length: Int, kind: Int,
                              dtype: Int, rank: Int) abi("C") -> Int:
    if function != _ECHO:
        return _bad_function(function)
    if index != 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_function_output: index " + String(index) + " is not an output of "
            + String(_ECHO_PATH))
    if kind != 0:
        _put(kind, _OUTPUT_KIND_DATA)
    if dtype != 0:
        _put(dtype, _DTYPE_TEXT)
    if rank != 0:
        _put(rank, -1)
    return _text_out("mojolearn_function_output", String("call"), name_buf, cap, length)


@export
def mojolearn_function_call(function: Int, n: Int, keys: Int, kinds: Int, numbers: Int, integers: Int, texts: Int,
                            tuples: Int, handles: Int, n_arrays: Int, array_keys: Int, arrays: Int, ranks: Int,
                            shapes: Int, dtypes: Int, n_dst: Int, dsts: Int, dst_ranks: Int, dst_shapes: Int,
                            dst_dtypes: Int, values: Int, n_values: Int, result: Int) abi("C") -> Int:
    """stub.echo: the record of the call ("function stub.echo", one "array" line per array, one "value" line per
    value), kept for stub_last_call and answered as the RESULT's TEXT field "call", minted in the core's store."""
    if function != _ECHO:
        return _bad_function(function)
    if result != 0:
        _put(result, 0)
    if n > 0 and kinds == 0:
        return _fail(CAPI_ARGUMENTS, "mojolearn_function_call: kinds must not be NULL with n " + String(n))
    if n_arrays > 0 and (arrays == 0 or ranks == 0 or dtypes == 0):
        return _fail(CAPI_ARGUMENTS, "mojolearn_function_call: arrays, ranks and dtypes must not be NULL with n_arrays "
            + String(n_arrays))
    try:
        var record = "function " + String(_ECHO_PATH) + "\n"
        for i in range(n_arrays):  # small-loop(the arrays of one call)
            var key = _c_text(_word(array_keys, i)) if array_keys != 0 else String("")
            var shape = _word(shapes, i) if shapes != 0 else 0
            record += _describe_array(key, _word(arrays, i), _word(ranks, i), shape, _word(dtypes, i))
        for i in range(n):  # small-loop(the values of one call)
            record += _describe_value(i, keys, kinds, numbers, integers, texts)
        _keep_last(record)
        var fields = List[ResultArray]()
        fields.append(_text_field(String("call"), record))
        if result != 0:
            _put(result, result_mint(function, fields^))
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


# ---- the RESULT readers: the C library's shells over the core's store (capi/mojolearn_core_capi.mojo), the same calls


@export
def mojolearn_result_get(result: Int, name: Int, dst: Int, dst_bytes: Int, dst_dtype: Int, rows: Int, cols: Int,
                         dtype: Int) abi("C") -> Int:
    if name == 0:
        return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn core C API: mojolearn_result_get: name must not be NULL")
    try:
        var kept = result_at(result)
        ref field = kept[].arrays[result_field(kept, _c_text(name))]
        if dst != 0 and dst_dtype >= 0 and (dst_dtype & RESULT_LAYOUT_STRIDED) != 0:
            result_copy_planes(field, dst)
        elif dst != 0:
            result_copy(field, dst, dst_bytes, dst_dtype)
        if rows != 0:
            _put(rows, field.rows)
        if cols != 0:
            _put(cols, field.byte_count() if field.dtype == RESULT_DTYPE_TEXT else (
                MEMBER_COLS_ZERO_WIDTH if field.is_zero_width() else field.cols))
        if dtype != 0:
            _put(dtype, field.dtype)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_result_shape(result: Int, name: Int, rank: Int, shape: Int) abi("C") -> Int:
    if name == 0 or rank == 0 or shape == 0:
        return _fail(CAPI_ARGUMENTS,
            "ValueError: mojolearn core C API: mojolearn_result_shape: name, rank and shape must not be NULL")
    try:
        var kept = result_at(result)
        ref field = kept[].arrays[result_field(kept, _c_text(name))]
        _put(rank, field.rank)
        var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape)
        for a in range(_RANK_MAX):  # small-loop(one field's axes: 8)
            s[a] = Int64(field.extent(a)) if a < field.rank else Int64(0)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_result_count(result: Int, count: Int) abi("C") -> Int:
    if count == 0:
        return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn core C API: mojolearn_result_count: count must not be NULL")
    try:
        _put(count, len(result_at(result)[].public))
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_result_name(result: Int, index: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:
    try:
        var kept = result_at(result)
        if index < 0 or index >= len(kept[].public):
            return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn core C API: mojolearn_result_name: index "
                + String(index) + " is not in 0 .. " + String(len(kept[].public) - 1))
        var at = kept[].public[index]
        return _text_out("the field name", kept[].arrays[at].name, buf, cap, length)
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_result_form(result: Int, form: Int) abi("C") -> Int:
    if form == 0:
        return _fail(CAPI_ARGUMENTS, "ValueError: mojolearn core C API: mojolearn_result_form: form must not be NULL")
    try:
        var kept = result_at(result)
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
        words[0] = Int64(kept[].form)
        words[1] = Int64(len(kept[].public))
        words[2] = Int64(1 if kept[].nested else 0)
        var names = 0
        for i in range(len(kept[].public)):  # small-loop(the public fields of one result)
            names += kept[].arrays[kept[].public[i]].name.byte_length() + 1
        words[3] = Int64(names)
        return CAPI_OK
    except error:
        return _fail(CAPI_REFUSED, String(error))


@export
def mojolearn_result_free(result: Int) abi("C") -> Int:
    # the stand-in's RESULTs own no state (the real library frees the states a result owned here)
    var owned = result_release_states(result)
    _ = len(owned)
    return CAPI_OK
