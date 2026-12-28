# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESULT READERS OF THE C INTERFACE, ONE BODY EACH (moved unchanged out of capi/mojolearn_core_capi.mojo,
2026-12-14): mojolearn_result_get / _shape / _count / _name / _form / _fields / _read / _notice over the core's RESULT
store (core/result_store.mojo). The C library's exports and the forms test's stand-in library's exports (src/capi/
tests/stand_in/stand_in.mojo) are each one call of these, so both libraries read a RESULT with the same code. Each
takes the C function's own words and answers its return code (0, 1 refused, 2 an argument refused), its words kept
as this thread's refusal (capi/capi_error.mojo `capi_error_set`, the C library's rule).

Cost: each export calls one of these with the same arguments (a direct call the compiler may inline); no lookup,
copy, lock or allocation is added on any path. A read copies the field once into the caller's buffer, as before.
"""
from core.result_store import (
    result_at, result_field, result_copy, result_copy_planes, result_notice_at, FunctionResultPtr,
    RESULT_LAYOUT_STRIDED, result_copy_times,
)
from core.admission_array import ADMIT_DTYPE_DATETIME_F64, admission_datetime_f64_unit_ns  # lane w711
from core.result_array import RESULT_DTYPE_TEXT, RESULT_SHARED_TABLE
from core.member_dtypes import MEMBER_COLS_ZERO_WIDTH, MEMBER_DATETIME_NS
from capi.capi_abi import CAPI_OK, CAPI_REFUSED, CAPI_ARGUMENTS
from capi.capi_error import capi_error_set
from core.text_utf8 import text_admitted  # the core's one text rule where a caller's text enters (as the C root's `_c_text`)
from core.result_keys import result_key_kind, result_key_integer, result_key_text  # THE KEY SEGMENTS' one decoder

comptime _RANK_MAX = 8  # core/function_call.mojo FUNCTION_RANK_MAX: the axes a RESULT field's shape answers
comptime _RESULT_FIELD_WORDS = 15  # capi/mojolearn_core.h MOJOLEARN_RESULT_FIELD_WORDS (lane w8-core: 14 -> 15, the unit)
comptime _RESULT_READ_WORDS = 8  # capi/mojolearn_core.h MOJOLEARN_RESULT_READ_WORDS


# ---- the C library's conventions (the same bodies as the C root's helpers of these names)


def _refused(var text: String) -> Int:
    capi_error_set(text^)
    return CAPI_REFUSED


def _arguments(text: String) -> Int:
    capi_error_set("ValueError: mojolearn core C API: " + text)
    return CAPI_ARGUMENTS


def _put(address: Int, value: Int):
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[] = Int64(value)


def _put_or_skip(address: Int, value: Int):
    if address != 0:
        _put(address, value)


def _c_text(address: Int) -> String:
    """The NUL-terminated text at `address` (a caller's const char*), copied once and made valid UTF-8 where it enters
    (core/text_utf8.mojo `text_admitted`, the C root's `_c_text` rule: agent task w281, the merge had left this copy on
    the old unchecked body)."""
    var bytes = List[UInt8]()
    if address == 0:
        return String("")
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var i = 0
    while src[unsafe_offset=i] != 0:  # small-loop(the bytes of one field name, once per read)
        bytes.append(src[unsafe_offset=i])
        i += 1
    return text_admitted(bytes^)


def _copy_text(text: String, buf: Int, cap: Int):
    """At most cap - 1 bytes of `text` and a NUL into `buf` (nothing when buf is 0 or cap <= 0)."""
    if buf == 0 or cap <= 0:
        return
    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)
    var bytes = text.as_bytes()
    var n = len(bytes) if len(bytes) < cap - 1 else cap - 1
    for k in range(n):  # small-loop(the bytes of one name, read once)
        dst[unsafe_offset=k] = bytes[k]
    dst[unsafe_offset=n] = 0


def _copy_name(text: String, buf: Int, cap: Int, what: String) raises:
    """`text` and a NUL into `buf` (nothing when buf is 0). A buffer too short for the whole text is REFUSED
    before anything is written (lane AUDIT-GEN: a truncated name with no length beside it cannot be told from a
    shorter real one). Callers check it before writing any other output."""
    if buf == 0:
        return
    if cap <= text.byte_length():
        raise Error("ValueError: mojolearn core C API: " + what + " '" + text + "' needs "
            + String(text.byte_length() + 1) + " bytes, the buffer holds " + String(cap))
    _copy_text(text, buf, cap)


# ---- the readers


def result_c_get(result: Int, name: Int, dst: Int, dst_bytes: Int, dst_dtype: Int, rows: Int, cols: Int,
                 dtype: Int) -> Int:
    """mojolearn_result_get: field `name` into `dst` (as stored, converted or column-major), its rows, cols and dtype."""
    if name == 0:
        return _arguments("mojolearn_result_get: name must not be NULL")
    try:
        var kept = result_at(result)
        ref field = kept[].arrays[result_field(kept, _c_text(name))]
        if dst != 0 and dst_dtype >= 0 and (dst_dtype & RESULT_LAYOUT_STRIDED) != 0:
            # lane core-forms (B7): a complex field into the caller's two planes (dst a mojolearn_strided with
            # MOJOLEARN_STRIDED_IMAG_PLANE: MATLAB / Octave's split complex), written once by the core. One bit test
            var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
            if field.dtype == MEMBER_DATETIME_NS and Int(w[unsafe_offset=1]) == ADMIT_DTYPE_DATETIME_F64:
                # lane w711: a date-time field into float64 ticks of the caller's unit (R's POSIXct seconds)
                result_copy_times(field, dst, admission_datetime_f64_unit_ns(Int(w[unsafe_offset=3]), Int(w[unsafe_offset=5]),
                                                                             "result field '" + field.name + "'"))
            else:
                result_copy_planes(field, dst)
        elif dst != 0:
            result_copy(field, dst, dst_bytes, dst_dtype)  # refused before writing when too short
        if rows != 0:
            _put(rows, field.rows)
        if cols != 0:
            # ABI 10 (decision (a)): a TEXT field (MOJOLEARN_DTYPE_TEXT: *rows NUL-ended values back to back, the
            # names of get_feature_names_out) answers its BYTE count in *cols, the dst_bytes its copy needs
            _put(cols, field.byte_count() if field.dtype == RESULT_DTYPE_TEXT else (
                MEMBER_COLS_ZERO_WIDTH if field.is_zero_width() else field.cols))  # parity-api: (n, 0) is not a vector
        if dtype != 0:
            _put(dtype, field.dtype)
        return CAPI_OK
    except error:
        return _refused(String(error))


def result_c_shape(result: Int, name: Int, rank: Int, shape: Int) -> Int:
    """A result field's rank (0 .. 8) and its extents into shape[0 .. 7] (the unused ones 0): the form of a field of
    rank > 2, whose `mojolearn_result_get` rows / cols are its row-major flat view (spec 9.5)."""
    if name == 0 or rank == 0 or shape == 0:
        return _arguments("mojolearn_result_shape: name, rank and shape must not be NULL")
    try:
        var kept = result_at(result)
        ref field = kept[].arrays[result_field(kept, _c_text(name))]
        _put(rank, field.rank)
        var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape)
        for a in range(_RANK_MAX):  # small-loop(one field's axes: 8)
            s[unsafe_offset=a] = Int64(field.extent(a)) if a < field.rank else Int64(0)
        return CAPI_OK
    except error:
        return _refused(String(error))


def result_c_count(result: Int, count: Int) -> Int:
    """mojolearn_result_count: the PUBLIC fields only (FunctionResult.public, made at mint)."""
    if count == 0:
        return _arguments("mojolearn_result_count: count must not be NULL")
    try:
        # lane adapters-thin (rows 13-15): the PUBLIC fields only (core/result_store.mojo FunctionResult.public, made at
        # mint): no '@' form field, no notice field; each still read by name
        _put(count, len(result_at(result)[].public))
        return CAPI_OK
    except error:
        return _refused(String(error))


def result_c_name(result: Int, index: Int, buf: Int, cap: Int, length: Int) -> Int:
    """mojolearn_result_name: the index-th public field's name by the text buffer protocol."""
    try:
        var kept = result_at(result)
        if index < 0 or index >= len(kept[].public):
            return _arguments("mojolearn_result_name: index " + String(index) + " is not in 0 .. "
                + String(len(kept[].public) - 1))
        var at = kept[].public[index]  # lane adapters-thin: the index-th PUBLIC field (one index, no scan)
        # the text buffer protocol (lane P3-W1B): *length first, so a refused buffer still answers the length
        if length != 0:
            _put(length, kept[].arrays[at].name.byte_length())
        _copy_name(kept[].arrays[at].name, buf, cap, "the field name")
        return CAPI_OK
    except error:
        return _refused(String(error))


def result_c_form(result: Int, form: Int) -> Int:
    """ABI 15 (lane adapters-thin, rows 11-15): THE FORM OF A RESULT, form[4] = (the answer form: "@form" or VALUE for one
    public field or FIELDS; the public field count; 1 when nested ("@nesting" held); 0). Three words the mint made
    (core/result_store.mojo FunctionResult.public / .form / .nested): no scan, no copy. Any thread."""
    if form == 0:
        return _arguments("mojolearn_result_form: form must not be NULL")
    try:
        var kept = result_at(result)
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
        words[unsafe_offset=0] = Int64(kept[].form)
        words[unsafe_offset=1] = Int64(len(kept[].public))
        words[unsafe_offset=2] = Int64(1 if kept[].nested else 0)
        # audit adopt-py (was 0, reserved): the public names' bytes, each NUL-ended, the `names` buffer
        # mojolearn_result_fields fills, so a whole RESULT's directory is this call and that one
        words[unsafe_offset=3] = Int64(_result_names_bytes(kept))
        return CAPI_OK
    except error:
        return _refused(String(error))


def _result_names_bytes(kept: FunctionResultPtr) -> Int:
    """The bytes of a RESULT's public field names, each with its NUL (mojolearn_result_form word 3,
    mojolearn_result_fields' *names_length). One pass over the few names, no copy."""
    var total = 0
    for i in range(len(kept[].public)):  # small-loop(the public fields of one result)
        total += kept[].arrays[kept[].public[i]].name.byte_length() + 1
    return total


def result_c_fields(result: Int, words: Int, n_fields: Int, names: Int, names_cap: Int, names_length: Int) -> Int:
    """Audit adopt-py: THE DIRECTORY OF A RESULT in one call (capi/mojolearn_core.h): per public field, in
    mojolearn_result_name's order, MOJOLEARN_RESULT_FIELD_WORDS words (its name's end in `names`, dtype, rank, eight
    extents, the bytes a read as stored copies, the address of those row-major bytes, its zero-width mark) and its name
    NUL-ended into `names`. The words the mint made, read in place: no copy of any field's bytes. Any thread."""
    try:
        var kept = result_at(result)
        var count = len(kept[].public)
        var total = _result_names_bytes(kept)
        if names_length != 0:
            _put(names_length, total)  # first: a refused buffer still answers the length
        if words == 0 and names == 0:
            return CAPI_OK
        if words == 0 or names == 0 or n_fields < count or names_cap < total:
            return _arguments("mojolearn_result_fields: the result has " + String(count) + " fields and "
                + String(total) + " name bytes; words must hold " + String(count) + " x "
                + String(_RESULT_FIELD_WORDS) + " words (n_fields " + String(n_fields) + ") and names "
                + String(total) + " bytes (names_cap " + String(names_cap) + ")")
        _ = _public_field_words(kept, words, names, names_cap)
        return CAPI_OK
    except error:
        return _refused(String(error))


def _public_field_words(kept: FunctionResultPtr, words: Int, names: Int, names_cap: Int) -> Int:
    var at = 0
    if kept[].form == RESULT_SHARED_TABLE:
        for i in range(len(kept[].public)):  # small-loop(the label keys of one shared table)
            at = _result_field_words(kept, kept[].public[i], kept[].public[0], words, i, names, names_cap, at)
    else:
        for i in range(len(kept[].public)):  # small-loop(the public fields of one result)
            var index = kept[].public[i]
            at = _result_field_words(kept, index, index, words, i, names, names_cap, at)
    return at


def _result_field_words(kept: FunctionResultPtr, index: Int, storage: Int, words: Int, slot: Int, names: Int, names_cap: Int,
                        at: Int) -> Int:
    """Field `index`'s MOJOLEARN_RESULT_FIELD_WORDS words at directory slot `slot` and its name NUL-ended at `names +
    at` (mojolearn_result_fields, mojolearn_result_read); answers the names' end. The words the mint made, read in
    place: no copy of the field's bytes. Once per field of one read."""
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=words)
    ref name = kept[].arrays[index].name
    ref field = kept[].arrays[storage]
    _copy_text(name, names + at, names_cap - at)
    var end = at + name.byte_length() + 1
    var base = _RESULT_FIELD_WORDS * slot
    w[unsafe_offset=base] = Int64(end)
    w[unsafe_offset=base + 1] = Int64(field.dtype)
    w[unsafe_offset=base + 2] = Int64(field.rank)
    for a in range(_RANK_MAX):  # small-loop(one field's axes: 8)
        w[unsafe_offset=base + 3 + a] = Int64(field.extent(a)) if a < field.rank else Int64(0)
    # audit w683a: a DEVICE FIELD (core/result_array.mojo RESULT_LAYOUT_DEVICE, ABI 17) answers byte count 0 and
    # address 0: its `data` is the header of device words, never elements, so no language's directory reader can copy
    # it as data; each such reader finds the bytes short of the extents and reads the field by name
    # (mojolearn_result_get), where `result_copy` refuses it in words naming mojolearn_result_dlpack. THE ONE PLACE
    # every runtime's generic RESULT reader goes through. One bit test per field per directory read
    var on_device = field.on_device()
    w[unsafe_offset=base + 3 + _RANK_MAX] = Int64(0 if on_device else field.byte_count())
    w[unsafe_offset=base + 4 + _RANK_MAX] = Int64(Int(field.data.unsafe_ptr()) if (len(field.data) > 0 and not on_device) else 0)
    w[unsafe_offset=base + 5 + _RANK_MAX] = Int64(1 if field.is_zero_width() else 0)
    w[unsafe_offset=base + 6 + _RANK_MAX] = Int64(field.unit)  # lane w8-core: a DATETIME / TIMEDELTA field's unit word, else -1
    return end


def result_c_read(result: Int, form: Int, words: Int, n_fields: Int, names: Int, names_cap: Int) -> Int:
    """Lane fields-form (2026-12-11, Andrew's approval of the adopt-r-matlab audit's ask): A WHOLE RESULT IN ONE CALL
    (capi/mojolearn_core.h): form[MOJOLEARN_RESULT_READ_WORDS] (mojolearn_result_form's four words, the form fields'
    count, every listed name's bytes, the filled mark) and, when `n_fields` and `names_cap` hold them, the directory of
    the public fields then the '@' form fields (mojolearn_result_fields' words and names). A short capacity is no
    refusal: the form words answer the sizes, nothing else is written, and the caller calls once more. Any thread."""
    if form == 0:
        return _arguments("mojolearn_result_read: form must not be NULL")
    try:
        var kept = result_at(result)
        var public = len(kept[].public)
        var formed = len(kept[].formed)
        var public_bytes = _result_names_bytes(kept)
        var total = public_bytes
        for i in range(formed):  # small-loop(the form fields of one result: at most six)
            total += kept[].arrays[kept[].formed[i]].name.byte_length() + 1
        var f = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=form)
        f[unsafe_offset=0] = Int64(kept[].form)
        f[unsafe_offset=1] = Int64(public)
        f[unsafe_offset=2] = Int64(1 if kept[].nested else 0)
        f[unsafe_offset=3] = Int64(public_bytes)
        f[unsafe_offset=4] = Int64(formed)
        f[unsafe_offset=5] = Int64(total)
        f[unsafe_offset=7] = Int64(0)
        var listed = public + formed
        if listed == 0:
            f[unsafe_offset=6] = Int64(1)  # nothing to list: the read is whole
            return CAPI_OK
        if words == 0 or names == 0 or n_fields < listed or names_cap < total:
            f[unsafe_offset=6] = Int64(0)  # the capacity is short: sized above, nothing else written
            return CAPI_OK
        var at = _public_field_words(kept, words, names, names_cap)
        for i in range(formed):  # small-loop(the form fields of one result: at most six)
            var index = kept[].formed[i]
            at = _result_field_words(kept, index, index, words, public + i, names, names_cap, at)
        f[unsafe_offset=6] = Int64(1)
        return CAPI_OK
    except error:
        return _refused(String(error))


def result_c_notice(result: Int, index: Int, category: Int, buf: Int, cap: Int, length: Int) -> Int:
    """ABI 11 (THE ONE LIST row 2, audit-p3-f1b): warning `index` of a RESULT, read from its reserved fields "notices" /
    "notice_categories" (core/result_store.mojo `result_notice_at`, lane W2-CORE): *length (first, always) and the text
    by the text buffer protocol, *category its class (1 UserWarning, 2 RuntimeWarning, 3 UndefinedMetricWarning). Past
    the end (or a RESULT with no warning): *category -1, *length 0, return 0 (the adapter's loop end). One read."""
    if index < 0:
        return _arguments("mojolearn_result_notice: index is 0, 1, ... (past the end answers category -1), got "
            + String(index))
    try:
        var kind = -1
        var text = String("")
        var held = result_notice_at(result, index, kind, text)
        if not held:
            _put_or_skip(category, -1)
            _put_or_skip(length, 0)
            return CAPI_OK
        _put_or_skip(length, text.byte_length())  # first: a refused buffer still answers the length
        _copy_name(text, buf, cap, "the notice text")
        _put_or_skip(category, kind)
        return CAPI_OK
    except error:
        return _refused(String(error))


def result_c_key(segment: Int, length: Int, kind: Int, integer: Int, buf: Int, cap: Int, out_length: Int) -> Int:
    """THE KEY A PATH SEGMENT ENCODES (capi/mojolearn_core.h mojolearn_result_key; core/result_keys.mojo, the one
    decoder): the `length` bytes at `segment` (one segment of a RESULT field's dotted name, a SHARED_TABLE key) as
    *kind (MOJOLEARN_VALUE_TEXT, _INT, _FLOAT, _BOOL, _NONE), *integer (an int key's value, a bool key's 1 / 0, else
    0) and its text into buf by the text buffer protocol (*out_length first, always; buf NULL asks the length alone; a
    buffer too short for the text and its NUL refused, nothing written to it; `length` + 4 bytes always hold it). kind,
    integer, out_length may be NULL. Reads the segment in place, writes no store and allocates nothing: any thread."""
    if length < 0 or (length > 0 and segment == 0):
        return _arguments("mojolearn_result_key: segment is NULL with length " + String(length))
    var which = result_key_kind(segment, length)
    var n = result_key_text(segment, length, which, 0)
    _put_or_skip(out_length, n)  # first: a refused buffer still answers the length
    _put_or_skip(kind, which)
    _put_or_skip(integer, result_key_integer(segment, length, which))
    if buf == 0:
        return CAPI_OK
    if cap <= n:
        return _arguments("mojolearn_result_key: the key needs " + String(n + 1) + " bytes, the buffer holds "
            + String(cap))
    _ = result_key_text(segment, length, which, buf)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)[unsafe_offset=n] = 0
    return CAPI_OK
