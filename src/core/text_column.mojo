# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TEXT COLUMN (lane w663, task L2 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 2: native
string columns): a list of texts as ONE offsets + bytes block, Arrow's utf8 / large_utf8 layout (capi/mojolearn_core.h
MOJOLEARN_VALUE_TEXT_COLUMN). `count` values; the UTF-8 bytes at `bytes`; `count` + 1 offsets at `offsets`, each
`width` bytes (4: int32, 8: int64); value k is the bytes [offsets[k], offsets[k + 1]). No value is NUL-ended and none
is joined by a separator, so a NUL is an ordinary byte and an empty value is an empty range.

  text_column_admit   the one admission of a caller's column (once per call, where it enters the core): the count,
                      the width, the addresses, the offsets non-decreasing from a non-negative first one, the bytes
                      valid UTF-8 with every value starting on a character; refused in words, never repaired
  text_column_offset  offset k of a column whose width is a COMPILE-TIME parameter (lane w663a): the reader of every
                      loop; a loop over a column's values is instantiated twice (int32, int64) and the width is
                      chosen once per task, outside the loop, so no read tests the width
  text_column_at      offset k when the width is known only at run time: one read outside every loop (a column's
                      first or last offset)
  text_column_items   the values as Strings and joined by chr(31): the TEXTS form every other reader of a list of str
                      takes (capi `_text_column_value` for a parameter that does not read the column in place)
  text_column_items_found   the same, a value holding a NUL named to the caller instead of refused
  text_column_pack    a TEXTS value's items (or one TEXT) as a column: the one form a column reader is lent
                      (core/function_call.mojo, a caller that sent the old TEXTS form)

PARALLEL: every pass over values or bytes is split across the host's cores (core/host_parallel.mojo
`host_parallelize`, the task count from core/host_predict_threads.mojo): admission is ONE pass (each task checks its
values' offsets, then its own byte range and its values' first bytes), the items and the pack write each value's
slot from offsets known before the pass. CARE: once per call that gives a column; nothing here runs for any other
value, and nothing runs per row of a fit. State: none. No device code (a column is host bytes on every column)."""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.text_utf8 import text_utf8_first_invalid

comptime _TC_U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _TC_IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _TC_I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _TC_I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _TC_StrP = MutPointer[String, MutUntrackedOrigin]

#: the two offset widths (Arrow utf8 int32, large_utf8 int64): capi/capi_abi.mojo CAPI_TEXT_COLUMN_NARROW / _WIDE
comptime TEXT_COLUMN_NARROW = 4
comptime TEXT_COLUMN_WIDE = 8
#: the most values a column holds (an Arrow array's length, and the int32 rows the name lookups write)
comptime TEXT_COLUMN_MAX = 2147483647
#: the chr(31) the TEXTS form joins its items with (core/member_schema_types.mojo SchemaValue.text)
comptime TEXT_COLUMN_SEPARATOR = 31


def _tc_tasks(units: Int, work: Int) -> Int:
    """The task count for `units` independent units of `work` scalar operations in all (at least one)."""
    return max(host_predict_task_count_work(max(1, units), max(1, work)), 1)


@always_inline
def text_column_offset[wide: Bool](offsets: Int, k: Int) -> Int:
    """Offset `k` of the column's offsets at `offsets` (int64 when `wide`, else int32): one load, the width a
    compile-time parameter (lane w663a: the reader inside every loop over a column's values; was a run-time test of the
    width on every read)."""
    comptime if wide:
        return Int(_TC_I64P(unsafe_from_address=offsets)[unsafe_offset=k])
    return Int(_TC_I32P(unsafe_from_address=offsets)[unsafe_offset=k])


@always_inline
def text_column_at(offsets: Int, wide: Bool, k: Int) -> Int:
    """Offset `k` when the width is known only at run time: for a read OUTSIDE a loop (a column's first or last offset).
    A loop over values uses `text_column_offset[wide]` in a body instantiated per width."""
    if wide:
        return text_column_offset[True](offsets, k)
    return text_column_offset[False](offsets, k)


@always_inline
def _tc_check_rows[wide: Bool](task: Int, chunk: Int, count: Int, offsets: Int, end: Int, src: _TC_U8P, bytes: Int,
                               mp: _TC_IntP):
    """One task's values of `text_column_admit` (the width a compile-time variant, chosen once per task)."""
    var lo = task * chunk
    var hi = min((task + 1) * chunk, count)
    if lo >= hi:
        return
    for k in range(lo, hi):  # this task's values: one compare a value
        if text_column_offset[wide](offsets, k + 1) < text_column_offset[wide](offsets, k):
            mp[unsafe_offset=2 * task] = k
            return
    var start = text_column_offset[wide](offsets, lo)
    var stop = text_column_offset[wide](offsets, hi)
    if start < 0 or stop > end:
        # (audit lane w669a: this task's offsets rise, but past the column's last offset or from below 0, so the
        # offsets fall somewhere else, which that task marks; its bytes are NOT read: they may lie outside the buffer.
        # Was: read from `start` to `stop`, past the bytes' end)
        return
    for k in range(lo, hi):  # this task's values: one compare a value (a value starting inside a character)
        var at = text_column_offset[wide](offsets, k)
        if at < end and (Int(src[unsafe_offset=at]) & 0xC0) == 0x80:
            mp[unsafe_offset=2 * task + 1] = k
            return
    var bad = text_utf8_first_invalid(bytes + start, stop - start)  # one call per task, never per value
    if bad >= 0:
        var position = start + bad
        for k in range(lo, hi):  # the refused path only: the value holding the byte
            if text_column_offset[wide](offsets, k + 1) > position:
                mp[unsafe_offset=2 * task + 1] = k
                return
        mp[unsafe_offset=2 * task + 1] = hi - 1


@always_inline
def _tc_make_rows[wide: Bool](task: Int, chunk: Int, count: Int, offsets: Int, first: Int, src: _TC_U8P, ip: _TC_StrP,
                              jp: _TC_U8P, mp: _TC_IntP):
    """One task's values of `text_column_items_found` (the width a compile-time variant, chosen once per task). A value
    holding a NUL marks the task (`mp[task]`, its first such value) and is made whole like any other."""
    for k in range(task * chunk, min((task + 1) * chunk, count)):  # this task's values
        var at = text_column_offset[wide](offsets, k)
        var length = text_column_offset[wide](offsets, k + 1) - at
        for b in range(length):  # this value's bytes: one compare a byte (the TEXTS decode's NUL scan, `_c_bytes`)
            if src[unsafe_offset=at + b] == 0:
                if mp[unsafe_offset=task] < 0:  # (reached only at a NUL)
                    mp[unsafe_offset=task] = k
                break
        ip[unsafe_offset=k] = String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=src.unsafe_offset(at), length=length)))
        if length > 0:
            # value k's place in the joined bytes: the bytes before it, then one separator per value before it
            unsafe_memcpy(dest=jp.unsafe_offset(at - first + k), src=src.unsafe_offset(at), count=length)


def text_column_admit(bytes: Int, offsets: Int, width: Int, count: Int, what: String) raises:
    """THE ADMISSION of a caller's text column (module note), refused in `what`'s words ("mojolearn_function_call:
    index"). One parallel pass: each task checks that its values' offsets do not decrease (the first one at 0 or
    above), then, when they do not, that its byte range is valid UTF-8 and that each of its values starts on a
    character (a value that starts on a continuation byte splits one). The first refused value is named."""
    if count < 0 or count > TEXT_COLUMN_MAX:
        raise Error("ValueError: " + what + " is a text column of " + String(count) + " values (0 .. "
            + String(TEXT_COLUMN_MAX) + ")")
    if width != TEXT_COLUMN_NARROW and width != TEXT_COLUMN_WIDE:
        raise Error("ValueError: " + what + " is a text column whose offsets are " + String(width)
            + " bytes wide (4: int32, 8: int64)")
    if count == 0:
        return
    if bytes == 0 or offsets == 0:
        raise Error("ValueError: " + what + " is a text column of " + String(count) + " values at "
            + ("NULL bytes" if bytes == 0 else "NULL offsets"))
    var wide = width == TEXT_COLUMN_WIDE
    var first = text_column_at(offsets, wide, 0)
    if first < 0:
        raise Error("ValueError: " + what + " is a text column whose first offset is " + String(first))
    var end = text_column_at(offsets, wide, count)
    var tasks = _tc_tasks(count, count + max(0, end - first))
    var chunk = host_predict_chunk(count, tasks)
    # per task: the first value whose next offset is below its own (-1 none), then the first value whose bytes are
    # not valid UTF-8 or that starts inside a character (-1 none)
    var marks = List[Int](length=2 * tasks, fill=-1)
    var mp = _TC_IntP(unsafe_from_address=Int(marks.unsafe_ptr()))
    var src = _TC_U8P(unsafe_from_address=bytes)

    def check_wide(task: Int) {imm chunk, imm count, imm offsets, imm end, imm src, imm bytes, imm mp}:
        _tc_check_rows[True](task, chunk, count, offsets, end, src, bytes, mp)

    def check_narrow(task: Int) {imm chunk, imm count, imm offsets, imm end, imm src, imm bytes, imm mp}:
        _tc_check_rows[False](task, chunk, count, offsets, end, src, bytes, mp)

    # the width chosen ONCE here (lane w663a): each variant's reads are one load, no test of the width
    if wide:
        host_parallelize(check_wide, tasks)
    else:
        host_parallelize(check_narrow, tasks)
    _ = len(marks)  # read through `mp` above
    for t in range(tasks):  # small-loop(the tasks' marks: one per core at most)
        if marks[2 * t] >= 0:
            var k = marks[2 * t]
            raise Error("ValueError: " + what + " is a text column whose offset " + String(k + 1) + " ("
                + String(text_column_at(offsets, wide, k + 1)) + ") is below offset " + String(k) + " ("
                + String(text_column_at(offsets, wide, k)) + ")")
    for t in range(tasks):  # small-loop(the tasks' marks)
        if marks[2 * t + 1] >= 0:
            raise Error("ValueError: " + what + " is a text column whose value " + String(marks[2 * t + 1])
                + " is not valid UTF-8 (a text column is UTF-8 bytes; each value starts on a character)")


def text_column_items(bytes: Int, offsets: Int, width: Int, count: Int, mut items: List[String],
                      what: String) raises -> String:
    """The `count` values of an ADMITTED column as Strings into `items` (emptied first) and, answered, joined by chr(31):
    the TEXTS form (core/member_schema_types.mojo SchemaValue.texts / .text). One parallel pass over the values (each
    value's bytes checked for a NUL, then its String made from them, valid by admission, and its bytes copied to their
    known place in the join, its separator after it). Paid only by a parameter that reads a list of str as items, as a
    TEXTS value paid its decode (the same Strings and the same NUL scan, made once).

    A VALUE HOLDING A NUL IS REFUSED here, in `what`'s words (lane w663a): the readers of the TEXTS form were written
    for items that cannot hold one (a TEXTS value's items are NUL-ended: the labels a function codes are packed
    NUL-ended, core/function_call.mojo; a text reaches C as a NUL-ended string), so a NUL would split or cut a value
    silently. The column readers (name_positions, category_codes, intersect_names: read in place, never through this
    function) and a tokenizer's batch (`text_column_items_found`) take a NUL as an ordinary byte."""
    var nul_at = -1
    var text = text_column_items_found(bytes, offsets, width, count, items, nul_at)
    if nul_at >= 0:
        raise Error("ValueError: " + what + " is a list of texts whose value " + String(nul_at)
            + " holds a NUL character; this parameter takes texts without one")
    return text^


def text_column_items_found(bytes: Int, offsets: Int, width: Int, count: Int, mut items: List[String],
                            mut nul_at: Int) -> String:
    """`text_column_items` with nothing refused (lane w855): every value made whole, `nul_at` the first one that holds a
    NUL (-1: none). For the caller that has a form a NUL is safe in (capi `_texts_tree`)."""
    nul_at = -1
    items = List[String]()
    if count <= 0:
        return String("")
    var wide = width == TEXT_COLUMN_WIDE
    var first = text_column_at(offsets, wide, 0)
    var span = text_column_at(offsets, wide, count) - first
    var joined_length = span + count - 1
    # every slot an empty String first (no heap), then each task assigns its own slots (distinct slots, no lock)
    items = List[String](length=count, fill=String(""))
    var ip = _TC_StrP(unsafe_from_address=Int(items.unsafe_ptr()))
    var joined = List[UInt8](length=joined_length, fill=UInt8(TEXT_COLUMN_SEPARATOR))
    var jp = _TC_U8P(unsafe_from_address=Int(joined.unsafe_ptr()))
    var src = _TC_U8P(unsafe_from_address=bytes)
    var tasks = _tc_tasks(count, count + span)
    var chunk = host_predict_chunk(count, tasks)
    var marks = List[Int](length=tasks, fill=-1)  # per task: its first value holding a NUL (-1 none)
    var mp = _TC_IntP(unsafe_from_address=Int(marks.unsafe_ptr()))

    def make_wide(task: Int) {imm chunk, imm count, imm offsets, imm first, imm src, imm ip, imm jp, imm mp}:
        _tc_make_rows[True](task, chunk, count, offsets, first, src, ip, jp, mp)

    def make_narrow(task: Int) {imm chunk, imm count, imm offsets, imm first, imm src, imm ip, imm jp, imm mp}:
        _tc_make_rows[False](task, chunk, count, offsets, first, src, ip, jp, mp)

    if wide:  # the width chosen once (lane w663a)
        host_parallelize(make_wide, tasks)
    else:
        host_parallelize(make_narrow, tasks)
    _ = len(marks)  # read through `mp` above
    for t in range(tasks):  # small-loop(the tasks' marks: one per core at most)
        if marks[t] >= 0:
            nul_at = marks[t]  # (the tasks' values ascend: the first mark is the first value)
            break
    var text = String(StringSlice(unsafe_from_utf8=Span(joined)))
    _ = len(joined)  # named again after the copy (AGENTS.md part 6)
    return text^


def text_column_pack(items: List[String], mut bytes: List[UInt8], mut offsets: List[Int64]):
    """A TEXTS value's `items` as a column: their bytes back to back into `bytes`, the `len(items)` + 1 int64 offsets
    into `offsets` (both emptied first). For a column reader given the old TEXTS form (a C caller's
    MOJOLEARN_VALUE_TEXTS): the offsets are one prefix over the items' lengths, then each item is copied to its place
    in parallel. Once per such value per call."""
    var count = len(items)
    offsets = List[Int64](length=count + 1, fill=Int64(0))
    var sources = List[Int](length=max(1, count), fill=0)
    var total = 0
    for k in range(count):  # small-loop(one add per item: the prefix the parallel copy needs, serial by nature)
        offsets[k] = Int64(total)
        sources[k] = Int(items[k].unsafe_ptr())
        total += items[k].byte_length()
    offsets[count] = Int64(total)
    bytes = List[UInt8](length=max(1, total), fill=UInt8(0))  # a real address for an entry that reads 0 bytes
    if total == 0:
        return
    var bp = _TC_U8P(unsafe_from_address=Int(bytes.unsafe_ptr()))
    var op = _TC_I64P(unsafe_from_address=Int(offsets.unsafe_ptr()))
    var sp = _TC_IntP(unsafe_from_address=Int(sources.unsafe_ptr()))
    var tasks = _tc_tasks(count, count + total)
    var chunk = host_predict_chunk(count, tasks)

    def copy(task: Int) {imm chunk, imm count, imm bp, imm op, imm sp}:
        for k in range(task * chunk, min((task + 1) * chunk, count)):  # this task's items
            var length = Int(op[unsafe_offset=k + 1]) - Int(op[unsafe_offset=k])
            if length > 0:
                unsafe_memcpy(dest=bp.unsafe_offset(Int(op[unsafe_offset=k])), src=_TC_U8P(unsafe_from_address=sp[unsafe_offset=k]), count=length)

    host_parallelize(copy, tasks)
    _ = len(sources)  # read through `sp` above
    _ = items


def text_column_lengths(lengths: Int, count: Int, mut offsets: List[Int64], what: String) raises:
    """A column given by its values' BYTE LENGTHS (`count` int64 at `lengths`; capi MOJOLEARN_TEXT_COLUMN_LENGTHS), made
    the column's own form: `count` + 1 int64 offsets into `offsets` (emptied first), the running sum a language had to
    make itself. A negative length, or a sum past an Int, is refused. One serial add per value: each offset needs the one
    before it, and an add is less than the fork of a parallel prefix below millions of values. Admitted after this as
    any other column is (`text_column_admit`)."""
    if count < 0 or count > TEXT_COLUMN_MAX:
        raise Error("ValueError: " + what + " is a text column of " + String(count) + " values (0 .. "
            + String(TEXT_COLUMN_MAX) + ")")
    if count > 0 and lengths == 0:
        raise Error("ValueError: " + what + " is a text column of " + String(count) + " values at NULL lengths")
    offsets = List[Int64](length=count + 1, fill=Int64(0))
    if count == 0:
        return
    var src = _TC_I64P(unsafe_from_address=lengths)
    var dst = _TC_I64P(unsafe_from_address=Int(offsets.unsafe_ptr()))
    var total = 0
    for k in range(count):  # the running sum (serial by nature: see above)
        var length = Int(src[unsafe_offset=k])
        if length < 0 or length > Int.MAX - total:
            raise Error("ValueError: " + what + " is a text column whose value " + String(k) + " has the length "
                + String(length))
        total += length
        dst[unsafe_offset=k + 1] = Int64(total)
    _ = len(offsets)
