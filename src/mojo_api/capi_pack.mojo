# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MOJO ADAPTER'S ONE PACKER OVER THE C ENTRIES (lane mojo-over-c, 2026-12-09; AGENTS.md part 2 "The core is Mojo
only": every language is an adapter over the C interface). The Mojo API calls the exported C functions of the built
library libmojolearn_core (capi/mojolearn_core.h; the wrappers of mojo_api/capi_extern.mojo, linked as every other
language links it: src/mojo_api/LINKING.md; lane mojo-link-c, 2026-12-11), so every call takes the same path a C,
Python, R, Julia, Rust, Go, C++, Lean or MATLAB caller takes: the entry's argument checks and refusal words, the
process lock the core takes at its entries, and the CPU column's forward of a GPU library (device='cpu' asked of a GPU
library is served by the CPU library beside it; every later call of that state is forwarded by its state's library
word). A Mojo program imports and compiles nothing of the core.

This file is the one place the Mojo API's values become the C words:

  named values   `CNamed`: a construction's, a fit's, a call's or a function's keys and `SchemaValue`s as the eight C
                 arrays (keys, kinds, numbers, integers, texts, tuples, handles) the entries decode (capi `_c_named_into`):
                 every kind the Mojo API makes (named_* in mojo_api/member.mojo) has its one C form below. Elements the
                 value owns (a NUMBERS / ARRAY / DICT's doubles, an INTEGERS' int64 words, a list's handles, a TREE's
                 node words) are passed BY ADDRESS, never copied; only texts are laid out (each needs its NUL).
  array block    `CArrays`: views (MemberMatrix) as the pointers, ranks, shape addresses and dtype words of an array
                 block (mojolearn_member_call_named, mojolearn_estimator_new_with_block), the caller's names NUL-ended.
  refusal        `capi_check(rc)`: a refused entry (return 1 or 2) raises the calling thread's last error text whole
                 (mojolearn_core_last_error): the core's words, class word first.
  RESULT         `result_*`: a RESULT handle's fields read by name (mojolearn_result_get / _shape / _count / _name /
                 _notice), freed once by its owner (mojolearn_result_free).

LIFETIME: every address a `CNamed` / `CArrays` holds points into the caller's values or into the struct's own buffers;
both must stay alive and unchanged until the entry returns (the callers name them again after the call: AGENTS.md
part 6). Nothing here is kept past a call except what the C rules keep (a LENT value: the state's pins).

CARE: built once per call that has named values (a few values, once per construction, fit or method call); a call
without them (predict, transform, score: mojolearn_member_call) builds nothing here. No loop over data values.
"""
from std.collections import Dict
from std.memory import bitcast, unsafe_memcpy
from std.atomic import Atomic, Ordering
from std.ffi import _Global
from mojo_api.values import MemberMatrix, SchemaValue, SCHEMA_INTEGERS_BOOLS, dtype_bytes, slot_word
# lane mojo-link-c: the header's words and the library's entries (mojo_api/capi_extern.mojo, generated from the headers;
# were core/member_abi.mojo, core/member_schema_types.mojo, core/member_param_tree.mojo, core/admission_array.mojo,
# capi/capi_abi.mojo and the C root itself, and five words copied here by hand: MOJOLEARN_DTYPE_TEXT, _DTYPE_NONE,
# _COLS_ZERO_WIDTH, _DEVICE_DEFAULT, _X_STEPS_SHIFT)
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_C64, MEMBER_C128, MEMBER_DATETIME_NS,
    SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
    SCHEMA_VALUE_DATETIMES, SCHEMA_VALUE_CALLABLE, SCHEMA_VALUE_BYTES, SCHEMA_VALUE_TREE, ADMIT_STRIDED_WORDS,
    TREE_LIST, TREE_DICT,
    CAPI_NOTICED, CAPI_VALUE_INTEGERS, CAPI_VALUE_TEXTS, CAPI_VALUE_TEXT_COLUMN, CAPI_VALUE_LENT, CAPI_VALUE_STRIDED,
    CAPI_VALUE_BOOLS,
    CAPI_DTYPE_TEXT, CAPI_DTYPE_NONE_WORD, CAPI_COLS_ZERO_WIDTH, CAPI_DEVICE_DEFAULT, CAPI_STEPS_SHIFT,
    CAPI_RESULT_FIELD_WORDS, CAPI_RESULT_READ_WORDS, CAPI_ABI_VERSION, CAPI_SCHEMA_HASH,
    mojolearn_core_abi_version, mojolearn_core_schema_hash, mojolearn_core_column, mojolearn_core_last_error,
    mojolearn_core_last_error_result, mojolearn_notice_details,
    mojolearn_result_get, mojolearn_result_shape, mojolearn_result_count, mojolearn_result_name,
    mojolearn_result_notice, mojolearn_result_free, mojolearn_estimator_notice, mojolearn_result_read,
    mojolearn_result_key,
    mojolearn_result_dlpack,  # lane w687 (L4): a RESULT's device field as a DLPack tensor
)
from mojo_api.values import DLPackTensor

#: An entry's success word (capi/mojolearn_core.h "RETURN AND ERRORS": 0 on success; the header names no #define)
comptime CAPI_OK = 0


# ---- the library: its handshake and its column


struct _Handshake(Defaultable, Movable):
    """The process's handshake verdict: `passed[0]` 1 once the linked library passed (the library a process links
    cannot change under it)."""

    var passed: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (a std `_Global`'s first creation may run it twice)
        self.passed = List[Int64](length=1, fill=Int64(0))


comptime _HANDSHAKE = _Global[StorageType=_Handshake, name="MojolearnMojoApiHandshakeV1", init_fn=_Handshake.__init__]


def capi_handshake() raises:
    """THE C HANDSHAKE (lane mojo-link-c): the linked library's C interface version and schema hash against the
    headers this adapter was generated from (mojo_api/capi_extern.mojo CAPI_ABI_VERSION / CAPI_SCHEMA_HASH), as every
    other language's runtime checks them at load; a library of another build is refused in words naming both.
    ONCE PER PROCESS (cxa-mojo-link; was two entry calls per construction, load and verify run, and
    mojolearn_core_abi_version runs the core's process setup and version publication, two slot lookups and a String,
    each time): the verdict is kept in one process slot, so every later construction pays one slot fetch and one
    acquire load. A refusal is not kept (each construction against a wrong library is refused again). The first call
    still runs mojolearn_core_abi_version, which is the core's once-per-process setup before any device context."""
    var slot = _HANDSHAKE.get_or_create_ptr()
    var word = slot_word(slot[].passed)
    if Atomic.load[ordering=Ordering.ACQUIRE](word) == Int64(1):
        return
    var abi = mojolearn_core_abi_version()
    var schema = mojolearn_core_schema_hash()
    if abi != CAPI_ABI_VERSION or schema != CAPI_SCHEMA_HASH:
        raise Error("RuntimeError: mojolearn Mojo API: the linked core library is of C interface " + String(abi)
            + " and schema " + String(schema) + "; this Mojo API was generated for C interface "
            + String(CAPI_ABI_VERSION) + " and schema " + String(CAPI_SCHEMA_HASH)
            + ": link the library built from the same Mojolearn version")
    Atomic.store[ordering=Ordering.RELEASE](word, Int64(1))


def core_column() raises -> List[Int]:
    """[device, vendor, mode] of the linked library's column (mojolearn_core_column: MOJOLEARN_DEVICE_*,
    MOJOLEARN_VENDOR_*, MOJOLEARN_MODE_*). One call; a refusal raises the core's words (cxa-mojo-link: the return word
    was dropped, so a refused call answered -1 words read as a column)."""
    var words = Array[Int64, 3](fill=Int64(-1))
    var at = Int(words.unsafe_ptr())
    capi_check(mojolearn_core_column(at, at + 8, at + 16))
    var column: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2])]
    return column^


# ---- the refusal


def capi_error() -> Error:
    """The calling thread's last refusal text, whole (mojolearn_core_last_error: its length, then its bytes). Read only
    after an entry refused: never on a call's success path."""
    var n = mojolearn_core_last_error(0, 0)
    if n <= 0:
        return Error("RuntimeError: mojolearn Mojo API: the core refused the call and left no text")
    var buf = List[UInt8](length=n + 1, fill=0)
    _ = mojolearn_core_last_error(Int(buf.unsafe_ptr()), n + 1)
    var text = String(StringSlice(unsafe_from_utf8=Span(buf)[:n]))
    _ = len(buf)  # read through its address above (AGENTS.md part 6)
    return Error(text^)


def error_details() raises -> Dict[String, String]:
    """What the calling thread's last refusal is, for a program: the core's stable identifier ("INVALID_ARGUMENT",
    "NOT_FITTED", ...) as `error`, then `operation`, `argument`, `reason`, `supported` and `see`, "" where the refusal
    states none (mojolearn_core_last_error_result). Read it in the `except` of the call that was refused, before another
    call on this thread; empty when the thread holds no refusal."""
    var handle = List[Int64](length=1, fill=Int64(0))
    var rc = mojolearn_core_last_error_result(Int(handle.unsafe_ptr()))
    var result = Int(handle[0])
    _ = len(handle)  # written through its address above (AGENTS.md part 6)
    if rc != CAPI_OK or result == 0:
        return Dict[String, String]()
    return _details_of(result)


def notice_details(text: String, operation: String = "") raises -> Dict[String, String]:
    """What a warning is, for a program: the same fields for a warning's words, `error` "NOT_CONVERGED" for a fit that
    stopped before it converged, "" for a warning about none of the identifiers' conditions (mojolearn_notice_details).
    `operation` is what was called ("Lasso"), "" to read it from the words."""
    var words = c_text(text)
    var called = c_text(operation)
    var handle = List[Int64](length=1, fill=Int64(0))
    var rc = mojolearn_notice_details(Int(words.unsafe_ptr()), Int(called.unsafe_ptr()) if operation.byte_length() > 0 else 0,
                                      Int(handle.unsafe_ptr()))
    _ = len(words) + len(called)  # read through their addresses above (AGENTS.md part 6)
    capi_check(rc)
    var result = Int(handle[0])
    _ = len(handle)
    return _details_of(result)


def _details_of(result: Int) raises -> Dict[String, String]:
    """The fields of what a refusal or a warning is, from its RESULT, which is freed. (The last three,
    a refusal's alternatives, are "" of a warning.)"""
    var found = Dict[String, String]()
    var names: List[String] = ["error", "operation", "argument", "reason", "supported", "see", "given", "nearest", "instead"]
    try:
        for i in range(len(names)):  # small-loop(nine fields)
            var bytes = result_text_bytes(result, names[i])
            var n = len(bytes) - 1 if len(bytes) > 0 else 0  # (less its NUL)
            found[names[i].copy()] = String(StringSlice(unsafe_from_utf8=Span(bytes)[:n]))
    finally:
        result_free(result)
    return found^


@always_inline
def capi_check(rc: Int) raises:
    """An entry's return word: 0 (or MOJOLEARN_NOTICED 3, a success that left a warning) passes; any other raises the
    core's text (`capi_error`). One compare per call."""
    if rc != CAPI_OK and rc != CAPI_NOTICED:
        raise capi_error()


# ---- texts


def c_text(text: String) -> List[UInt8]:
    """`text`'s UTF-8 bytes and a NUL: a `const char *` for one call (its address: `Int(t.unsafe_ptr())`). One small
    copy per name passed (a class, attribute, key or field name: once per call that names one)."""
    var view = text.as_bytes()
    var n = len(view)
    var out = List[UInt8](length=n + 1, fill=0)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(),
                      src=view.unsafe_ptr(), count=n)
    return out^


def text_of(bytes: List[UInt8], n: Int) -> String:
    """The first `n` bytes of `bytes` as a String (a text an entry wrote by the text buffer protocol)."""
    if n <= 0:
        return String("")
    return String(StringSlice(unsafe_from_utf8=Span(bytes)[:n]))


@always_inline
def _address(values: List[Float64]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) > 0 else 0


@always_inline
def _address(values: List[Int64]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) > 0 else 0


def _holds_nul(text: String) -> Bool:
    """Whether `text` holds a NUL byte (a TEXT value would end there: `CNamed.add` sends it as a TREE leaf)."""
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one text value's bytes, once per call)
        if view[i] == 0:
            return True
    return False



# ---- named values: the eight C arrays of capi `_c_named_into`


struct CNamed(Movable):
    """The n named values of one call in the C form (capi/mojolearn_core.h "NAMED VALUES"; the entries' decoder,
    capi/mojolearn_core_capi.mojo `_c_named_into`): `keys` NUL-ended in one buffer, `kinds` / `numbers` / `integers`
    one word each, and `texts` / `tuples` / `handles` one address each (0: not read). `takes_handles` says a value
    needs an entry that takes `handles` (an ESTIMATOR / ESTIMATOR_LIST, a TREE, BYTES): the fit entry refuses them in
    words. Addresses point into the caller's values (alive for the call) or into this value's own text buffers."""

    var n: Int
    var keys: CKeys
    # the six arrays in ONE buffer of 8-byte words, sized once (a call with no values allocates nothing): [kinds n |
    # numbers n (float64 words) | integers n | texts n | tuples n | handles n]
    var words: List[Int64]
    var text_store: List[List[UInt8]]
    var word_store: List[List[Int64]]
    var takes_handles: Bool

    def __init__(out self, keys: List[String]):
        self.n = len(keys)
        self.keys = CKeys(keys)
        self.words = List[Int64]()
        if self.n > 0:
            self.words = List[Int64](length=6 * self.n, fill=Int64(0))
        self.text_store = List[List[UInt8]]()
        self.word_store = List[List[Int64]]()
        self.takes_handles = False

    @always_inline
    def _at(self, part: Int) -> Int:
        """The address of array `part` (0 kinds .. 5 handles); 0 for a call with no values."""
        return Int(self.words.unsafe_ptr()) + 8 * self.n * part if self.n > 0 else 0

    @always_inline
    def keys_at(self) -> Int:
        return self.keys.keys_at()

    @always_inline
    def kinds_at(self) -> Int:
        return self._at(0)

    @always_inline
    def numbers_at(self) -> Int:
        return self._at(1)

    @always_inline
    def integers_at(self) -> Int:
        return self._at(2)

    @always_inline
    def texts_at(self) -> Int:
        return self._at(3)

    @always_inline
    def tuples_at(self) -> Int:
        return self._at(4)

    @always_inline
    def handles_at(self) -> Int:
        return self._at(5)

    def _keep_bytes(mut self, var bytes: List[UInt8]) -> Int:
        """Keep `bytes` for the call; its address (moving a List moves its pointer, never its elements)."""
        var at = Int(bytes.unsafe_ptr())
        self.text_store.append(bytes^)
        return at

    def _text(mut self, text: String) -> Int:
        """One NUL-ended text (a TEXT value, a CALLABLE's repr, a DICT's or a list's joined names)."""
        return self._keep_bytes(c_text(text))

    def _texts(mut self, items: List[String], nul: Bool) -> Int:
        """Items back to back, each followed by a NUL (`nul`: a TEXTS value, a TREE's node texts) or not (BYTES, read
        by their lengths), in one buffer sized once."""
        var total = 0
        for k in range(len(items)):  # small-loop(the items of one value, once per call)
            total += items[k].byte_length() + (1 if nul else 0)
        var bytes = List[UInt8](length=max(total, 1), fill=0)
        var base = Int(bytes.unsafe_ptr())
        var at = 0
        for k in range(len(items)):  # small-loop(the items of one value): one copy of each item's bytes
            var view = items[k].as_bytes()
            var m = len(view)
            if m > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + at),
                              src=view.unsafe_ptr(),
                              count=m)
            at += m + (1 if nul else 0)
        return self._keep_bytes(bytes^)

    def _column_offsets(mut self, items: List[String]) -> Int:
        """Lane w663 (task L2): the `len(items)` + 1 int64 offsets of `items` as a TEXT COLUMN's (the first 0, each
        item's bytes after the one before: the bytes `_texts(items, False)` lays out), kept for the call."""
        var words = List[Int64](capacity=len(items) + 1)
        var at = 0
        words.append(Int64(0))
        for k in range(len(items)):  # small-loop(the items of one value, once per call)
            at += items[k].byte_length()
            words.append(Int64(at))
        return self._words(words^)

    def _words(mut self, var words: List[Int64]) -> Int:
        var at = Int(words.unsafe_ptr()) if len(words) > 0 else 0
        self.word_store.append(words^)
        return at

    def _strided_f32(mut self, data: Int, count: Int, cols: Int) -> Int:
        """A `mojolearn_strided` descriptor (22 int64 words) of the caller's dense float32 memory: a LENT float32 value
        (`lend_f32`, an NN block's in-place state), which the construction takes as a view (capi `_lent_f32`)."""
        var d = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
        d[0] = Int64(data)
        d[1] = Int64(MEMBER_F32)
        if cols > 0:
            d[2] = 2
            d[6] = Int64(count // cols)
            d[7] = Int64(cols)
            d[14] = Int64(4 * cols)
            d[15] = 4
        else:
            d[2] = 1
            d[6] = Int64(count)
            d[14] = 4
        return self._words(d^)

    def _shaped(mut self, v: SchemaValue) -> Int:
        """The `mojolearn_strided` descriptor of a shaped value over the elements it holds (C order, in their own type:
        `exact`'s words are their bytes), kept for the call; its address (lane w560-array-params, `named_shaped`). Once
        per such value (lane w712, deleted: every element converted from float64 to the element type here)."""
        var d = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
        var rank = len(v.shape)
        d[0] = Int64(_address(v.exact))
        d[1] = Int64(v.elem_dtype)
        d[2] = Int64(rank)
        var step = dtype_bytes(v.elem_dtype)
        for k in range(rank - 1, -1, -1):  # small-loop(the axes of one value: at most eight)
            d[6 + k] = Int64(v.shape[k])
            d[14 + k] = Int64(step)  # C order: the byte strides
            step *= v.shape[k]
        return self._words(d^)

    def add(mut self, i: Int, v: SchemaValue):
        """Value `v` in its C form as value `i` (capi `_c_named_into`, kind by kind). Never copies a value's
        elements."""
        var kind = v.kind
        var number = v.number
        var integer = Int64(0)
        var text = 0
        var tuple_at = 0
        var handle = 0
        if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
            integer = v.integer  # the exact int64 (ABI 5: integers stay integers)
        elif kind == SCHEMA_VALUE_TEXT:
            # A TEXT value ends at its NUL (a text holding one was cut there in silence): such a text travels as a TREE
            # whose TEXT leaf carries its length (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"), as Python sends
            # it. ABI 16 (lane w663, task L2): a LIST of texts is ONE TEXT COLUMN, its items' bytes back to back
            # (`_texts`, no NUL after each) and their int64 offsets (`_column_offsets`), width 8: a NUL inside an item is
            # an ordinary byte (was: such a list sent as a TREE list of leaves, and every item scanned for one)
            if len(v.texts) > 0:
                kind = CAPI_VALUE_TEXT_COLUMN
                integer = Int64(len(v.texts))
                number = 8.0
                text = self._texts(v.texts, False)
                tuple_at = self._column_offsets(v.texts)
            elif _holds_nul(v.text):
                var words: List[Int64] = [Int64(SCHEMA_VALUE_TEXT), Int64(v.text.byte_length() + 1)]
                kind = SCHEMA_VALUE_TREE
                integer = Int64(1)  # one node: the TEXT leaf is the root
                handle = self._words(words^)
                tuple_at = self._words(List[Int64](length=1, fill=Int64(0)))  # its double, 0.0
                text = self._text(v.text)  # (every byte, then the NUL that still ends the leaf)
                self.takes_handles = True
            else:
                text = self._text(v.text)
        elif kind == SCHEMA_VALUE_NUMBERS:
            if len(v.exact) > 0:
                kind = CAPI_VALUE_INTEGERS  # exact int64 elements (a vector: numbers 0 columns); tensor ids too
                number = 0.0
                integer = Int64(len(v.exact))
                tuple_at = _address(v.exact)
            else:
                integer = Int64(len(v.numbers))
                tuple_at = _address(v.numbers)
        elif kind == SCHEMA_VALUE_ARRAY and len(v.shape) > 0 and v.elem_dtype >= 0:
            # lane w560-array-params (`named_shaped`): an array of any rank and element type DESCRIBED (INTEGERS for an
            # integer dtype, ARRAY for a float one), as a caller's array reaches the core from every adapter
            number = Float64(v.cols)
            integer = Int64(1)
            for k in range(len(v.shape)):  # small-loop(the axes of one value: at most eight)
                integer *= Int64(v.shape[k])
            var floats = v.elem_dtype == MEMBER_F32 or v.elem_dtype == MEMBER_F64
            kind = (SCHEMA_VALUE_ARRAY if floats else CAPI_VALUE_INTEGERS) | CAPI_VALUE_STRIDED
            if v.integer == Int64(SCHEMA_INTEGERS_BOOLS):
                kind |= CAPI_VALUE_BOOLS  # a boolean mask (named_bools)
            tuple_at = self._shaped(v)
        elif kind == SCHEMA_VALUE_ARRAY:
            number = Float64(v.cols)
            if v.lent_data != 0:
                integer = Int64(v.lent_count)
                if v.lent_dtype == MEMBER_F32:
                    # a LENT float32 value described (capi ABI 15, PW-4): a view where the core lends, else copied
                    kind = SCHEMA_VALUE_ARRAY | CAPI_VALUE_LENT | CAPI_VALUE_STRIDED
                    tuple_at = self._strided_f32(v.lent_data, v.lent_count, v.cols)
                else:
                    kind = SCHEMA_VALUE_ARRAY | CAPI_VALUE_LENT
                    tuple_at = v.lent_data
            elif len(v.exact) > 0:
                kind = CAPI_VALUE_INTEGERS  # exact int64 elements in `cols` columns
                integer = Int64(len(v.exact))
                tuple_at = _address(v.exact)
            else:
                integer = Int64(len(v.numbers))
                tuple_at = _address(v.numbers)
        elif kind == SCHEMA_VALUE_DICT and len(v.keys) > 0:
            # a dict of text keys as ONE TREE like any nested value (a DICT node, then each key's TEXT leaf and its value's:
            # a text, or a number where texts[k] is empty): the core reads it as the dict it is (lane w712, deleted: the
            # keys and texts joined by separators, one inside a key splitting it in silence)
            var entries = len(v.keys)
            var words: List[Int64] = [Int64(TREE_DICT | (entries << 8)), Int64(0)]
            var doubles = List[Int64](length=1 + 2 * entries, fill=Int64(0))  # (one float64 a node, by its bits)
            var leaves: List[String] = [String("")]
            for k in range(entries):  # small-loop(the entries of one dict value)
                words.append(Int64(SCHEMA_VALUE_TEXT))
                words.append(Int64(v.keys[k].byte_length() + 1))
                leaves.append(v.keys[k].copy())
                if k < len(v.texts) and v.texts[k].byte_length() > 0:
                    words.append(Int64(SCHEMA_VALUE_TEXT))
                    words.append(Int64(v.texts[k].byte_length() + 1))
                    leaves.append(v.texts[k].copy())
                else:
                    words.append(Int64(SCHEMA_VALUE_FLOAT))
                    words.append(Int64(0))
                    leaves.append(String(""))
                    doubles[2 + 2 * k] = bitcast[DType.int64](v.numbers[k])
            kind = SCHEMA_VALUE_TREE
            integer = Int64(1 + 2 * entries)
            handle = self._words(words^)
            tuple_at = self._words(doubles^)
            text = self._texts(leaves, True)
            self.takes_handles = True
        elif kind == SCHEMA_VALUE_DICT:
            tuple_at = _address(v.numbers)
            integer = Int64(len(v.numbers) // 2)  # numeric keys: n keys then n values
        elif kind == SCHEMA_VALUE_ESTIMATOR:
            integer = v.handles[0] if len(v.handles) > 0 else v.integer
            self.takes_handles = True
        elif kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            integer = Int64(len(v.handles))
            handle = _address(v.handles)
            if len(v.keys) > 0:
                # lane w712: the names NUL-ended and DESCRIBED with their byte count: any character but NUL may be in a
                # name, and the core refuses a NUL (was: joined at a separator, one inside a name splitting it)
                kind = SCHEMA_VALUE_ESTIMATOR_LIST | CAPI_VALUE_STRIDED
                var d = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
                d[0] = Int64(self._texts(v.keys, True))
                d[1] = Int64(CAPI_DTYPE_TEXT)
                d[2] = 1
                var total = 0
                for k in range(len(v.keys)):  # small-loop(the names of one list value)
                    total += v.keys[k].byte_length() + 1
                d[5] = Int64(total)
                d[6] = Int64(len(v.keys))
                tuple_at = self._words(d^)
            self.takes_handles = True
        elif kind == SCHEMA_VALUE_DATETIMES:
            number = Float64(v.cols)
            if len(v.exact) > 0:
                integer = Int64(len(v.exact))
                tuple_at = _address(v.exact)
            else:
                var words = List[Int64](capacity=len(v.numbers))
                for k in range(len(v.numbers)):  # small-loop(the elements of one parameter value, once per call)
                    words.append(Int64(Int(v.numbers[k])))
                integer = Int64(len(words))
                tuple_at = self._words(words^)
        elif kind == SCHEMA_VALUE_CALLABLE:
            text = self._text(v.text)
        elif kind == SCHEMA_VALUE_BYTES:
            integer = Int64(len(v.texts))
            text = self._texts(v.texts, False)
            handle = _address(v.exact)  # the items' int64 lengths
            self.takes_handles = True
        elif kind == SCHEMA_VALUE_TREE:
            integer = Int64(len(v.numbers))  # n nodes: 2n words, n doubles, n texts
            handle = _address(v.exact)
            tuple_at = _address(v.numbers)
            text = self._texts(v.texts, True)
            self.takes_handles = True
        var n = self.n
        self.words[i] = Int64(kind)
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=self.numbers_at())[unsafe_offset=i] = number
        self.words[2 * n + i] = integer
        self.words[3 * n + i] = Int64(text)
        self.words[4 * n + i] = Int64(tuple_at)
        self.words[5 * n + i] = Int64(handle)


def c_named(keys: List[String], values: List[SchemaValue]) raises -> CNamed:
    """`keys` and `values` (one key per value) in the C form: the keys NUL-ended in one buffer, the six arrays in one,
    each value by `CNamed.add`. Once per call that has named values; a call with none allocates nothing here."""
    var n = len(values)
    if len(keys) != n:
        raise Error("ValueError: mojolearn Mojo API: " + String(len(keys)) + " keys for " + String(n) + " values")
    var out = CNamed(keys)
    for i in range(n):  # small-loop(the call's values)
        out.add(i, values[i])
    return out^


# ---- an array block (mojolearn_member_call_named, mojolearn_estimator_new_with_block)


struct CArrays(Movable):
    """Views as an array block: `ptrs[i]` the elements (0: an absent optional array), `ranks[i]` its rank (a view: 1
    when cols is 0, else 2, or a `with_shape` view's rank 3 .. 8; the any-rank constructor: its shape's length),
    `shapes[i]` the address of its extents (a `with_shape` view's: the caller's own extents),
    `dtypes[i]` its dtype word; `keys` the caller's names NUL-ended (none: the declared order). Sized once (no growth
    after the addresses are taken). The one layout of an array block in the Mojo API (and its native checks)."""

    var n: Int
    # ONE buffer of 8-byte words, sized once (no arrays: nothing allocated): [ptrs n | ranks n | shape addresses n |
    # dtypes n | extents 2n]
    var words: List[Int64]
    var keys: CKeys

    def __init__(out self, arrays: List[MemberMatrix], array_keys: List[String]):
        var n = len(arrays)
        self.n = n
        self.words = List[Int64]()
        if n > 0:
            self.words = List[Int64](length=6 * n, fill=Int64(0))
        var base = Int(self.words.unsafe_ptr())
        for k in range(n):  # driver-loop: over the call's arrays (a few)
            self.words[k] = Int64(arrays[k].data)
            # (lane w651a: a view of rank 3 .. 8, MemberMatrix.with_shape, gives its rank and the address of the
            # caller's own extents, read in place; else rank 1 or 2 from cols, its extents the rows / cols words below.
            # One compare per array per call)
            var rank = arrays[k].rank
            self.words[n + k] = Int64(rank if rank > 0 else (1 if arrays[k].cols == 0 else 2))
            self.words[2 * n + k] = Int64(arrays[k].extents if rank > 0 else base + 8 * (4 * n + 2 * k))
            self.words[3 * n + k] = Int64(arrays[k].dtype)
            self.words[4 * n + 2 * k] = Int64(arrays[k].rows)
            self.words[4 * n + 2 * k + 1] = Int64(arrays[k].cols)
        # the names: NUL-ended in one buffer (none: the declared order, nothing allocated)
        self.keys = CKeys(array_keys)

    def __init__(out self, *, datas: List[Int], shapes: List[List[Int]], dtypes: List[Int],
                 array_keys: List[String]) raises:
        """Arrays of ANY RANK as the same block (lane mojo-fix: THE ONE LAYOUT of an array block; was laid out by hand
        again in Member.call_admit_nd and in the native checks' `admit_impl`): array k at `datas[k]` (0: an absent
        optional array) of extents `shapes[k]` (row-major, axis 0 first; its length the rank: the entry takes 0 .. 8 and
        refuses others in its words) and dtype word `dtypes[k]`. ONE buffer of 8-byte words sized once: [ptrs n |
        ranks n | shape addresses n | dtypes n | extents (the sum of the ranks)]."""
        var n = len(datas)
        if len(shapes) != n or len(dtypes) != n:
            raise Error("ValueError: mojolearn Mojo API: " + String(n) + " arrays with " + String(len(shapes))
                + " shapes and " + String(len(dtypes)) + " dtypes")
        var total = 0
        for k in range(n):  # small-loop(the call's arrays: a few)
            total += len(shapes[k])
        var words = List[Int64]()
        if n > 0:
            words = List[Int64](length=4 * n + total, fill=Int64(0))
        var base = Int(words.unsafe_ptr())
        var at = 4 * n
        for k in range(n):  # driver-loop: over the call's arrays (a few)
            words[k] = Int64(datas[k])
            words[n + k] = Int64(len(shapes[k]))
            words[2 * n + k] = Int64(base + 8 * at)
            words[3 * n + k] = Int64(dtypes[k])
            for j in range(len(shapes[k])):  # small-loop(the array's extents)
                words[at] = Int64(shapes[k][j])
                at += 1
        self.n = n
        self.words = words^  # (a List's heap block does not move with the value: the addresses above stay valid)
        self.keys = CKeys(array_keys)

    def __init__(out self, *, places: Int, array_keys: List[String]):
        """A block of `places` arrays, eight extents each, that the caller fills with `put` and `put_extent` (lane w886: a
        function call's arrays, laid out by a copy of this struct in functions.mojo). ONE buffer sized once: [ptrs n |
        ranks n | shape addresses n | dtypes n | extents 8n]."""
        self.n = places
        self.words = List[Int64]()
        if places > 0:
            self.words = List[Int64](length=12 * places, fill=Int64(0))
        var base = Int(self.words.unsafe_ptr())
        for k in range(places):  # small-loop(the call's arrays: a few)
            self.words[2 * places + k] = Int64(base + 8 * (4 * places + 8 * k))
        self.keys = CKeys(array_keys)

    @always_inline
    def put(mut self, k: Int, data: Int, rank: Int, dtype: Int):
        """Array k of a block made with `places`: its elements' address, rank and dtype word."""
        self.words[k] = Int64(data)
        self.words[self.n + k] = Int64(rank)
        self.words[3 * self.n + k] = Int64(dtype)

    @always_inline
    def put_extent(mut self, k: Int, axis: Int, extent: Int64):
        self.words[4 * self.n + 8 * k + axis] = extent

    @always_inline
    def extents_at(self, k: Int) -> Int:
        """The address of array k's extents."""
        return Int(self.words[2 * self.n + k])

    @always_inline
    def _at(self, part: Int) -> Int:
        return Int(self.words.unsafe_ptr()) + 8 * self.n * part if self.n > 0 else 0

    @always_inline
    def ptrs_at(self) -> Int:
        return self._at(0)

    @always_inline
    def ranks_at(self) -> Int:
        return self._at(1)

    @always_inline
    def shapes_at(self) -> Int:
        return self._at(2)

    @always_inline
    def dtypes_at(self) -> Int:
        return self._at(3)

    @always_inline
    def keys_at(self) -> Int:
        return self.keys.keys_at()


struct CKeys(Movable):
    """Names as a C `const char *const *` (a call's keywords, an array block's or a function call's array keys): ONE
    buffer of 8-byte words sized once, the n addresses first and the names' bytes after them, each NUL-ended by the
    fill; none: nothing allocated and `keys_at` 0 (the declared order)."""

    var n: Int
    var words: List[Int]

    def __init__(out self, names: List[String]):
        self.n = len(names)
        self.words = List[Int]()
        if self.n == 0:
            return
        var total = 0
        for i in range(self.n):  # small-loop(the call's names)
            total += names[i].byte_length() + 1
        self.words = List[Int](length=self.n + (total + 7) // 8, fill=0)
        var base = Int(self.words.unsafe_ptr())
        var at = base + 8 * self.n  # the bytes, after the addresses
        for i in range(self.n):  # small-loop(the call's names): one copy of each name's bytes, NUL-ended by the fill
            var view = names[i].as_bytes()
            var m = len(view)
            if m > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at),
                              src=view.unsafe_ptr(),
                              count=m)
            self.words[i] = at
            at += m + 1

    @always_inline
    def keys_at(self) -> Int:
        return Int(self.words.unsafe_ptr()) if self.n > 0 else 0


# ---- RESULT handles: read by name (mojolearn_result_*)


def result_has(result: Int, name: String) -> Bool:
    """Field `name` exists in RESULT `result` (one sizing read; a missing field's refusal is left unread)."""
    if result == 0:
        return False
    var words = Array[Int64, 3](fill=Int64(0))
    var key = c_text(name)
    var at = Int(words.unsafe_ptr())
    var rc = mojolearn_result_get(result, Int(key.unsafe_ptr()), 0, 0, -1, at, at + 8, at + 16)
    _ = len(key)
    _ = words[0]
    return rc == CAPI_OK


def result_size(result: Int, name: String) raises -> List[Int]:
    """[rows, cols, dtype] of field `name` (a TEXT field: cols its byte count; a zero-width one cols
    MOJOLEARN_COLS_ZERO_WIDTH); refused in the core's words when there is no such field."""
    var words = Array[Int64, 3](fill=Int64(0))
    var key = c_text(name)
    var at = Int(words.unsafe_ptr())
    capi_check(mojolearn_result_get(result, Int(key.unsafe_ptr()), 0, 0, -1, at, at + 8, at + 16))
    _ = len(key)
    var out: List[Int] = [Int(words[0]), Int(words[1]), Int(words[2])]
    return out^


def result_rank(result: Int, name: String) raises -> Int:
    """The rank (0 .. 8) of field `name` (mojolearn_result_shape)."""
    var rank = Array[Int64, 1](fill=Int64(0))
    var shape = Array[Int64, 8](fill=Int64(0))
    var key = c_text(name)
    capi_check(mojolearn_result_shape(result, Int(key.unsafe_ptr()), Int(rank.unsafe_ptr()), Int(shape.unsafe_ptr())))
    _ = len(key)
    _ = shape[0]
    return Int(rank[0])


def result_shape(result: Int, name: String) raises -> List[Int]:
    """The extents of field `name`, axis 0 first (its rank of them: [] a rank-0 value; mojolearn_result_shape)."""
    var rank = Array[Int64, 1](fill=Int64(0))
    var shape = Array[Int64, 8](fill=Int64(0))
    var key = c_text(name)
    capi_check(mojolearn_result_shape(result, Int(key.unsafe_ptr()), Int(rank.unsafe_ptr()), Int(shape.unsafe_ptr())))
    _ = len(key)
    var r = min(Int(rank[0]), 8)
    var out = List[Int](capacity=r)
    for a in range(r):  # small-loop(the field's axes: at most 8)
        out.append(Int(shape[a]))
    return out^


@always_inline
def _elements(size: List[Int]) -> Int:
    """The element count of a sized field (cols 0: a vector of rows; zero width: none)."""
    if size[1] == CAPI_COLS_ZERO_WIDTH:
        return 0
    return size[0] * (size[1] if size[1] > 0 else 1)


def result_f64(result: Int, name: String) raises -> List[Float64]:
    """Field `name`'s elements as float64 row-major, copied once by the core (a complex field as its (re, im) parts);
    a TEXT field is refused in words."""
    var size = result_size(result, name)
    if size[2] == CAPI_DTYPE_TEXT:
        raise Error("ValueError: mojolearn Mojo API: field '" + name + "' is text: read it with texts()")
    var count = _elements(size)
    if size[2] == MEMBER_C64 or size[2] == MEMBER_C128:  # the parts
        count *= 2
    var out = List[Float64](length=count, fill=0.0)
    if count > 0:
        var key = c_text(name)
        capi_check(mojolearn_result_get(result, Int(key.unsafe_ptr()), Int(out.unsafe_ptr()), count * 8, MEMBER_F64,
                                        0, 0, 0))
        _ = len(key)
    return out^


def result_i64(result: Int, name: String) raises -> List[Int64]:
    """Field `name`'s elements as int64 (exact), copied once by the core."""
    var size = result_size(result, name)
    if size[2] == CAPI_DTYPE_TEXT:
        raise Error("ValueError: mojolearn Mojo API: field '" + name + "' is text: read it with texts()")
    var count = _elements(size)
    var out = List[Int64](length=count, fill=Int64(0))
    if count > 0:
        var key = c_text(name)
        capi_check(mojolearn_result_get(result, Int(key.unsafe_ptr()), Int(out.unsafe_ptr()), count * 8, MEMBER_I64,
                                        0, 0, 0))
        _ = len(key)
    return out^


def result_text_bytes(result: Int, name: String) raises -> List[UInt8]:
    """A TEXT field's bytes as stored: its values NUL-ended back to back (refused for a field that is not text)."""
    var size = result_size(result, name)
    if size[2] != CAPI_DTYPE_TEXT:
        raise Error("ValueError: mojolearn Mojo API: field '" + name + "' is not text: read it with f64()")
    var out = List[UInt8](length=size[1], fill=0)
    if size[1] > 0:
        var key = c_text(name)
        capi_check(mojolearn_result_get(result, Int(key.unsafe_ptr()), Int(out.unsafe_ptr()), size[1], -1, 0, 0, 0))
        _ = len(key)
    return out^


def result_names(result: Int) raises -> List[String]:
    """The PUBLIC field names of a RESULT in its order (no '@' form field, no notice field): the RESULT's one read
    (lane fields-form: mojolearn_result_read, one call; was a count call and two name calls per field)."""
    return ResultDir.read(result).public_names()


def result_key_name(name: String) raises -> String:
    """A RESULT field's dotted name with each segment's KEY decoded by the core (mojolearn_result_key, capi/mojolearn_core.h
    THE KEY SEGMENTS), joined with '.' again, the segment boundary kept: a '.' or '%' INSIDE a decoded key is written
    "%2E" / "%25", so the name splits at every '.' into exactly its keys. "t.%s7.%T" answers "t.7.True" (a text key "7",
    a bool key's text); "npde_tests.a%2Eb" (the text key "a.b") answers "npde_tests.a%2Eb", never "npde_tests.a.b",
    which would read as two levels; a float key 1.5 is "1%2E5". The Mojo API has no nested mapping form (a mapping's
    fields follow flat, FunctionOutputs), so the boundary is kept in the flat name: a key is recovered by splitting at
    '.' and writing "%2E" back as '.' and "%25" as '%'. One call per segment, each into the one buffer of the name's
    length + 4 bytes (a segment's text never exceeds its length + 3 bytes and its NUL); the segment is read in place. A
    name with no encoded segment answers itself. Once per field a call lists by its key (FunctionOutputs' trailing
    fields), never per element."""
    var view = name.as_bytes()
    var n = len(view)
    if n == 0:
        return String("")
    var base = Int(view.unsafe_ptr())
    var buf = List[UInt8](length=n + 4, fill=0)
    var length = List[Int64](length=1, fill=Int64(0))
    var decoded = String("")
    var start = 0
    for i in range(n + 1):  # small-loop(the name's bytes, once per field read)
        if i < n and Int(view[i]) != 46:  # (46: '.', the segment separator)
            continue
        if start > 0:
            decoded += "."
        if i > start:
            capi_check(mojolearn_result_key(base + start, i - start, 0, 0, Int(buf.unsafe_ptr()), len(buf),
                                            Int(length.unsafe_ptr())))
            var got = Int(length[0])
            var plain = True
            for j in range(got):  # small-loop(the decoded key's bytes)
                if Int(buf[j]) == 46 or Int(buf[j]) == 37:  # (46 '.', 37 '%')
                    plain = False
                    break
            if plain:
                decoded += text_of(buf, got)
            else:
                # the key's own '.' and '%' written "%2E" / "%25": the boundary between keys stays the bare '.'
                var esc = List[UInt8](capacity=3 * got)
                for j in range(got):  # small-loop(the decoded key's bytes)
                    var b = Int(buf[j])
                    if b == 46 or b == 37:
                        esc.append(UInt8(37))
                        esc.append(UInt8(50))
                        esc.append(UInt8(69) if b == 46 else UInt8(53))
                    else:
                        esc.append(buf[j])
                decoded += text_of(esc, len(esc))
        start = i + 1
    _ = name.byte_length()  # (its bytes were read through their address: named again, AGENTS.md part 6)
    return decoded^


#: capi/mojolearn_core.h MOJOLEARN_RESULT_FIELD_WORDS / MOJOLEARN_RESULT_READ_WORDS (lane fields-form)
comptime _FIELD_WORDS = CAPI_RESULT_FIELD_WORDS
comptime _READ_WORDS = CAPI_RESULT_READ_WORDS
comptime _READ_FIELDS = 16  # the first read's capacity: fields
comptime _READ_NAMES = 1024  # and name bytes
#: the first read's capacity, for a caller making the read with its answer (the answer-and-read entries)
comptime RESULT_READ_FIELDS = _READ_FIELDS
comptime RESULT_READ_NAMES = _READ_NAMES
comptime RESULT_FIELD_WORDS = _FIELD_WORDS


struct ResultDir(Movable):
    """THE ONE READ OF A RESULT (lane fields-form; capi/mojolearn_core.h mojolearn_result_read): its form words, then the
    directory of its public fields (in its order) and of its '@' form fields ("@nesting", "@handles", "@present", ...):
    dtype, rank, extents, the bytes a read as stored copies and their address (readable until the RESULT is freed).
    ONE call for a RESULT of up to 16 fields and 1024 name bytes, two for a larger one. A field it lists is sized and,
    where read as stored, copied with no further call; `result` 0 (or a read never made) is an empty directory, every
    reader then reading by name as before."""

    var result: Int
    var form: Array[Int64, _READ_WORDS]
    var words: List[Int64]
    var names: List[String]  # the public fields, then the form fields

    def __init__(out self):
        self.result = 0
        self.form = Array[Int64, _READ_WORDS](fill=Int64(0))
        self.words = List[Int64]()
        self.names = List[String]()

    @staticmethod
    def read(result: Int) raises -> Self:
        """The read of `result` (one call; 0: the empty directory)."""
        var d = Self()
        if result == 0:
            return d^
        var words = List[Int64](length=_FIELD_WORDS * _READ_FIELDS, fill=Int64(0))
        var bytes = List[UInt8](length=_READ_NAMES, fill=0)
        capi_check(mojolearn_result_read(result, Int(d.form.unsafe_ptr()), Int(words.unsafe_ptr()), _READ_FIELDS,
                                         Int(bytes.unsafe_ptr()), _READ_NAMES))
        d.take(result, words^, bytes^)
        return d^

    def take(mut self, result: Int, var words: List[Int64], var bytes: List[UInt8]) raises:
        """The directory from a first read already made into `form` (mojolearn_result_read's, or the answer-and-read
        entries' mojolearn_estimator_present_read / _get_params_read): the second read only when the capacity was
        short."""
        if self.form[6] == 0:
            var listed = Int(self.form[1] + self.form[4])
            var nb = max(Int(self.form[5]), 1)
            words = List[Int64](length=_FIELD_WORDS * max(listed, 1), fill=Int64(0))
            bytes = List[UInt8](length=nb, fill=0)
            capi_check(mojolearn_result_read(result, Int(self.form.unsafe_ptr()), Int(words.unsafe_ptr()), listed,
                                             Int(bytes.unsafe_ptr()), nb))
            if self.form[6] == 0:
                raise Error("RuntimeError: mojolearn Mojo API: the result answered no directory")
        var n = Int(self.form[1] + self.form[4])
        var names = List[String](capacity=n)
        var start = 0
        for i in range(n):  # driver-loop: over the RESULT's fields, once per RESULT
            var end = Int(words[_FIELD_WORDS * i])
            names.append(String(StringSlice(unsafe_from_utf8=Span(bytes)[start:end - 1])))
            start = end
        self.result = result
        self.words = words^
        self.names = names^

    def public_names(self) -> List[String]:
        """The public field names, in the RESULT's order."""
        var n = min(Int(self.form[1]), len(self.names))
        var out = List[String](capacity=n)
        for k in range(n):  # small-loop(the RESULT's public fields)
            out.append(self.names[k].copy())
        return out^

    def index(self, name: String) -> Int:
        """The index of field `name` (public or form field), -1 when the read does not list it."""
        for k in range(len(self.names)):  # small-loop(the RESULT's few names)
            if self.names[k] == name:
                return k
        return -1

    @always_inline
    def word(self, k: Int, j: Int) -> Int:
        """Directory word j of field k."""
        return Int(self.words[_FIELD_WORDS * k + j])

    def size(self, k: Int) -> List[Int]:
        """[rows, cols, dtype] of field k as mojolearn_result_get's sizing answers them (`result_size`): rank 0 one
        value, a vector cols 0, a matrix rows x cols, rank above 2 its first extent x the rest, a zero-width field cols
        MOJOLEARN_COLS_ZERO_WIDTH, a TEXT field its values and its byte count."""
        var dtype = self.word(k, 1)
        var rank = self.word(k, 2)
        var rows = 1 if rank == 0 else self.word(k, 3)
        var cols = 0
        if self.word(k, 13) != 0:
            cols = CAPI_COLS_ZERO_WIDTH
        elif dtype == CAPI_DTYPE_TEXT:
            cols = self.word(k, 11)
        elif rank >= 2:
            cols = 1
            for a in range(1, min(rank, 8)):  # small-loop(the field's axes: at most 8)
                cols *= self.word(k, 3 + a)
        var out: List[Int] = [rows, cols, dtype]
        return out^

    def shape(self, k: Int) -> List[Int]:
        """Field k's extents, axis 0 first (`result_shape`)."""
        var r = min(self.word(k, 2), 8)
        var out = List[Int](capacity=r)
        for a in range(r):  # small-loop(the field's axes: at most 8)
            out.append(self.word(k, 3 + a))
        return out^

    def copy_into(self, k: Int, dst: Int, n: Int) -> Bool:
        """Field k's stored bytes into `dst` when they are exactly `n` bytes (no call); False otherwise."""
        if self.word(k, 11) != n:
            return False
        if n > 0 and self.word(k, 12) != 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=self.word(k, 12)), count=n)
        return True

    def at(self, result: Int, name: String) -> Int:
        """Field `name`'s index when this is `result`'s directory, else -1 (read by name)."""
        if result == 0 or self.result != result:
            return -1
        return self.index(name)

    def listed(self, result: Int) -> Bool:
        """This is `result`'s directory (it lists every public and form field)."""
        return result != 0 and self.result == result


# ---- THE ONE READ's readers (lane fields-form): each answers from `d` (RESULT `result`'s directory: no call) where it
# lists the field and the bytes are read as stored, else by name as before (result_has / _size / _f64 / _i64 /
# _text_bytes). One per field read.


def dir_has(d: ResultDir, result: Int, name: String) -> Bool:
    """Field `name` (public or '@') is in RESULT `result`: the directory's answer, else one sizing read."""
    if d.listed(result):
        return d.index(name) >= 0
    return result_has(result, name)


def dir_size(d: ResultDir, result: Int, name: String) raises -> List[Int]:
    """[rows, cols, dtype] of field `name` (`result_size`'s answer)."""
    var k = d.at(result, name)
    if k >= 0:
        return d.size(k)
    return result_size(result, name)


def dir_f64(d: ResultDir, result: Int, name: String) raises -> List[Float64]:
    """Field `name`'s elements as float64 (`result_f64`'s answer): a float64 field copied from its stored bytes."""
    var k = d.at(result, name)
    if k >= 0 and d.word(k, 1) == MEMBER_F64:
        var out = List[Float64](length=_elements(d.size(k)), fill=0.0)
        if d.copy_into(k, Int(out.unsafe_ptr()), len(out) * 8):
            return out^
    return result_f64(result, name)


def dir_i64(d: ResultDir, result: Int, name: String) raises -> List[Int64]:
    """Field `name`'s elements as int64 (`result_i64`'s answer): an int64 or datetime64[ns] field (int64 nanoseconds
    since 1970) copied from its stored bytes. (wave2 w2-mojo: a DATETIME_NS field went to `result_i64`, which the core
    refused, "not dtype 15": resample's datetime column; its stored words are the answer, copied, no conversion.)"""
    var k = d.at(result, name)
    if k >= 0 and (d.word(k, 1) == MEMBER_I64 or d.word(k, 1) == MEMBER_DATETIME_NS):
        var out = List[Int64](length=_elements(d.size(k)), fill=Int64(0))
        if d.copy_into(k, Int(out.unsafe_ptr()), len(out) * 8):
            return out^
    return result_i64(result, name)


def dir_bytes(d: ResultDir, result: Int, name: String) raises -> List[UInt8]:
    """A uint8 / bool field's bytes as stored (`@present`): from the directory, else read by name as uint8 words."""
    var k = d.at(result, name)
    if k >= 0:
        var out = List[UInt8](length=d.word(k, 11), fill=0)
        if d.copy_into(k, Int(out.unsafe_ptr()), len(out)):
            return out^
    var words = result_i64(result, name)
    var out = List[UInt8](capacity=len(words))
    for i in range(len(words)):  # small-loop(a few flag bytes)
        out.append(UInt8(Int(words[i])))
    return out^


def dir_text_bytes(d: ResultDir, result: Int, name: String) raises -> List[UInt8]:
    """A TEXT field's bytes as stored (`result_text_bytes`' answer), from the directory."""
    var k = d.at(result, name)
    if k >= 0 and d.word(k, 1) == CAPI_DTYPE_TEXT:
        var out = List[UInt8](length=d.word(k, 11), fill=0)
        if d.copy_into(k, Int(out.unsafe_ptr()), len(out)):
            return out^
    return result_text_bytes(result, name)


def notices_into(family: Int, handle: Int, result: Int, mut texts: List[String], mut categories: List[Int]) raises:
    """THE ONE WARNING LOOP (lane thin9-g3, py-thin's `_warn`; was two, `Member.notices` and `result_notices`): the
    warnings of RESULT `result` (mojolearn_result_notice: past the end answers category -1; `handle` 0), or of state
    `handle` of `family` (mojolearn_estimator_notice: its count first; `result` 0), in Python's order, each text read by
    THE TEXT BUFFER PROTOCOL (`TextBuffer`). Mojo has no warnings module: the caller reads them. A handful per call."""
    var count = Array[Int64, 1](fill=Int64(-1))  # (a RESULT: no count, read to the end)
    if handle != 0:
        capi_check(mojolearn_estimator_notice(family, handle, -1, 0, 0, 0, 0, Int(count.unsafe_ptr())))
    var k = 0
    while count[0] < 0 or k < Int(count[0]):  # small-loop(the call's warnings: a handful)
        var category = Array[Int64, 1](fill=Int64(0))
        var c = Int(category.unsafe_ptr())
        var t = TextBuffer()
        if handle != 0:
            capi_check(mojolearn_estimator_notice(family, handle, k, 0, 0, t.length_at(), c, 0))
        else:
            capi_check(mojolearn_result_notice(result, k, c, 0, 0, t.length_at()))
            if Int(category[0]) < 0:
                return
        t.size()
        if handle != 0:
            capi_check(mojolearn_estimator_notice(family, handle, k, t.at(), t.cap(), 0, 0, 0))
        else:
            capi_check(mojolearn_result_notice(result, k, 0, t.at(), t.cap(), 0))
        texts.append(t.text())
        categories.append(Int(category[0]))
        k += 1


struct TextBuffer(Movable):
    """THE TEXT BUFFER PROTOCOL'S BUFFER, ONCE (lane thin9-g3, py-thin's `_text_answer`; each reader had its own copy of
    the sizing word, the n + 1 byte buffer and the text made of it): an entry's sizing call writes the byte count at
    `length_at()`; `size()` allocates count + 1 bytes once; the copy call writes into `at()` / `cap()`; `text()` is the
    String (the count's bytes, the NUL left out). One per text read."""

    var length: List[Int64]
    var bytes: List[UInt8]

    def __init__(out self):
        self.length = List[Int64](length=1, fill=Int64(0))
        self.bytes = List[UInt8]()

    @always_inline
    def length_at(self) -> Int:
        return Int(self.length.unsafe_ptr())

    @always_inline
    def count(self) -> Int:
        return max(Int(self.length[0]), 0)

    def size(mut self):
        self.bytes = List[UInt8](length=self.count() + 1, fill=0)

    @always_inline
    def at(self) -> Int:
        return Int(self.bytes.unsafe_ptr())

    @always_inline
    def cap(self) -> Int:
        return len(self.bytes)

    def text(self) -> String:
        return text_of(self.bytes, min(self.count(), len(self.bytes) - 1))


def result_dlpack(result: Int, name: String) raises -> DLPackTensor:
    """Lane w687 (L4; ABI 17): RESULT field `name` that lives on the device (a Program's run on CUDA / ROCm tensors
    given no output arrays: "output0", ...) as the owner of the core's DLPack export (kDLCUDA / kDLROCM, no copy),
    which holds the RESULT's device bytes until it is dropped; `result_free` may come before or after. A host field is
    refused in the core's words. One C call per output, never per element."""
    var key = c_text(name)
    var managed = List[Int64](length=1, fill=Int64(0))
    capi_check(mojolearn_result_dlpack(result, Int(key.unsafe_ptr()), 0, Int(managed.unsafe_ptr())))
    _ = len(key)  # (named after the call that read it)
    return DLPackTensor(Int(managed[0]))


def result_free(result: Int):
    """Free RESULT `result` once (0: nothing). Never raises (a destructor's helper)."""
    if result != 0:
        _ = mojolearn_result_free(result)
