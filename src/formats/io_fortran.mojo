# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FORTRAN'S UNFORMATTED SEQUENTIAL FILES (scipy.io's FortranFile), by the layout the gfortran manual documents and the common compilers
share: a WRITE statement makes a record, its bytes between two marks that each state how many they are.

THE CALLER SAYS what the file does not: the marks' type (`header_dtype`: four bytes for nearly every compiler, eight for some), and
what the numbers of a record are. A dtype is a name (float64, int32, complex128) or NumPy's code (f8, i4, c16), with > before it for
numbers whose greatest byte stands first, and a count before that: '3f8' is three numbers. A record of several things is their dtypes
with commas between them; one without a count is one number, but the last, which is what is left of the record.

A record past 2 GiB is a chain of pieces, as gfortran and Intel's compiler write it with four-byte marks: a mark whose top bit is set,
a negative number, stands before a piece that another follows and behind a piece that follows another. Read and written.

NOT COVERED, for the file has no word of it: which compiler wrote it, records of formatted or direct-access files, and the padding a
compiler puts into a derived type.

One pass over the marks, each of which says where the next one is; the numbers of a record are turned over the host's cores. No state."""
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FN_I32, FN_I64, FN_U32, FN_U8, FnArray, fn_item_bytes, fn_lent
from core.member_dtypes import MEMBER_I16, MEMBER_I8, MEMBER_U16, MEMBER_U64
from core.result_array import result_shaped
from formats.formats_io import mi_i32, mi_i64
from formats.io_mat_read import mat_stored_bytes
from formats.io_words import IoAnswer

#: the most bytes of one piece of a record with four-byte marks (gfortran's own: 2^31 - 9)
comptime _PIECE = 2147483639


def _refused(text: String) -> Error:
    return Error("ValueError: mojolearn.io.FortranFile: " + text)


def _cut_short(text: String) -> Error:
    """The file ends inside a record."""
    return Error("FortranFormattingError: mojolearn.io.FortranFile: " + text)


struct Numbers(Copyable, Movable):
    """What some numbers of a record are."""
    var dtype: Int
    var big: Bool
    var count: Int  #: -1: not stated

    def __init__(out self, dtype: Int, big: Bool, count: Int):
        self.dtype = dtype
        self.big = big
        self.count = count

    def item(self) -> Int:
        """A number's bytes."""
        return fn_item_bytes(self.dtype)

    def word(self) -> Int:
        """The bytes that stand in the file's order: a number's, of a complex one those of each part."""
        return self.item() // 2 if self.dtype == FN_C64 or self.dtype == FN_C128 else self.item()


def _named_dtype(name: String, text: String) raises -> Int:
    var names: List[String] = [
        "float64", "f8", "float32", "f4", "int32", "i4", "int64", "i8", "uint8", "u1", "int8", "i1", "int16", "i2", "uint16", "u2",
        "uint32", "u4", "uint64", "u8", "complex64", "c8", "complex128", "c16",
    ]
    var codes: List[Int] = [
        FN_F64, FN_F32, FN_I32, FN_I64, FN_U8, MEMBER_I8, MEMBER_I16, MEMBER_U16, FN_U32, MEMBER_U64, FN_C64, FN_C128,
    ]
    for k in range(len(names)):  # small-loop(the names)
        if names[k] == name:
            return codes[k // 2]
    raise Error("TypeError: mojolearn.io.FortranFile: '" + text + "' is no dtype of a record: a name (float64) or a code (f8), > before it "
                + "for the greatest byte first, a count before that (3f8), several with commas between them")


def _one(text: String) raises -> Numbers:
    """One dtype: a count, an order of bytes, a name."""
    var bytes = text.as_bytes()
    var i = 0
    var count = 0
    while i < len(bytes) and i < 15 and bytes[i] >= UInt8(48) and bytes[i] <= UInt8(57):  # small-loop(a count's digits)
        count = 10 * count + Int(bytes[i]) - 48
        i += 1
    var stated = i > 0
    var big = False
    if i < len(bytes) and (bytes[i] == UInt8(60) or bytes[i] == UInt8(61) or bytes[i] == UInt8(62)):  # < = >
        big = bytes[i] == UInt8(62)
        i += 1
    return Numbers(_named_dtype(String(text[byte=i:text.byte_length()]), text), big, count if stated else -1)


def record_numbers(text: String) raises -> List[Numbers]:
    """The dtypes of one record; those before the last without a count are one number."""
    var parts = List[Numbers]()
    for piece in text.split(","):  # small-loop(a record's dtypes)
        parts.append(_one(String(String(piece).strip())))
    for k in range(len(parts) - 1):  # small-loop(as above)
        if parts[k].count < 0:
            parts[k].count = 1
    return parts^


def _mark(text: String) raises -> Numbers:
    """The marks' type: four or eight bytes, whichever sign it names."""
    var mark = _one(text)
    if mark.count >= 0 or (mark.dtype != FN_U32 and mark.dtype != FN_I32 and mark.dtype != MEMBER_U64 and mark.dtype != FN_I64):
        raise Error("ValueError: mojolearn.io.FortranFile: header_dtype must be uint32, int32, uint64 or int64, with < or > before it or "
                    + "without, got '" + text + "'")
    return mark^


def _mark_at(data: List[UInt8], at: Int, mark: Numbers) raises -> Int:
    var size = mark.item()
    if size > len(data) - at:
        raise _cut_short("the file ends inside a record's mark")
    return mi_i32(data, at, mark.big) if size == 4 else mi_i64(data, at, mark.big)


# ---------------------------------------------------------------- reading


def _record_into(mut answer: IoAnswer, path: String, data: List[UInt8], start: Int, size: Int, parts: List[Numbers], record: Int) raises:
    """One record's bytes as an array, or as a tuple of them."""
    if len(parts) > 1:
        answer.nesting.as_tuple(path, len(parts))
    var at = start
    var stop = start + size
    for k in range(len(parts)):  # small-loop(the record's dtypes)
        var item = parts[k].item()
        var count = parts[k].count if parts[k].count >= 0 else (stop - at) // item
        if count > (stop - at) // item or (k == len(parts) - 1 and at + count * item != stop):
            raise _refused("record " + String(record) + " has " + String(size) + " bytes, which its dtype does not fill")
        var word = parts[k].word()
        var bytes = mat_stored_bytes(data, at, count * (item // word), word, parts[k].big)
        answer.put(result_shaped(path + "." + String(k) if len(parts) > 1 else path.copy(), parts[k].dtype, [count], bytes^))
        at += count * item


def fortran_read(mut answer: IoAnswer, data: List[UInt8], header: String, dtypes: List[String]) raises:
    """FortranFile(..): the list `records`."""
    var mark = _mark(header)
    var layouts = List[List[Numbers]]()
    if len(dtypes) == 0:
        var plain: List[Numbers] = [Numbers(FN_U8, False, -1)]
        layouts.append(plain^)
    for k in range(len(dtypes)):  # small-loop(the dtypes given)
        layouts.append(record_numbers(dtypes[k]))
    var wide = mark.item()
    var at = 0
    var found = 0
    while at < len(data):  # driver-loop: over the records, each mark saying where the next stands
        if len(layouts) > 1 and found >= len(layouts):
            raise _refused("dtypes has " + String(len(layouts)) + " items and the file more records; give one for each, or one for all")
        var joined = List[UInt8]()
        var start = 0
        var size = 0
        var pieces = 0
        while True:  # small-loop(a record's pieces: one but past 2 GiB)
            var head = _mark_at(data, at, mark)
            var more = head < 0
            var here = -head if more else head
            if (more and wide == 8) or here > len(data) - at - 2 * wide:
                raise _cut_short("the mark of record " + String(found) + " says " + String(head)
                                 + " bytes, which the file has not: header_dtype is another, or this is no such file")
            var tail = _mark_at(data, at + wide + here, mark)
            if tail != (-here if pieces > 0 else here):
                raise _refused("the marks of record " + String(found) + " differ: " + String(head) + " before it and " + String(tail) + " behind it")
            if more or pieces > 0:
                joined.extend(Span(data)[at + wide : at + wide + here])
            start = at + wide
            size += here
            pieces += 1
            at += 2 * wide + here
            if not more:
                break
        var path = "records." + String(found)
        ref parts = layouts[found if len(layouts) > 1 else 0]
        if pieces > 1:
            _record_into(answer, path, joined, 0, size, parts, found)
        else:
            _record_into(answer, path, data, start, size, parts, found)
        found += 1
    if len(layouts) > 1 and found < len(layouts):
        raise _refused("dtypes has " + String(len(layouts)) + " items and the file " + String(found) + " records")
    answer.nesting.as_list("records", found)


# ---------------------------------------------------------------- writing


def _put_mark(mut file: List[UInt8], value: Int, mark: Numbers):
    var size = mark.item()
    for b in range(size):  # small-loop(a mark's bytes)
        var shift = 8 * (size - 1 - b) if mark.big else 8 * b
        file.append(UInt8((value >> shift) & 255))


def fortran_written(arrays: List[FnArray], groups: List[Int], header: String) raises -> List[UInt8]:
    """fortran_write's bytes: a record of each array, or of as many of them as the next item of `groups` says; the order of bytes is
    the marks'."""
    var mark = _mark(header)
    var sizes = groups.copy()
    if len(sizes) == 0:
        sizes = List[Int](length=len(arrays), fill=1)
    var held = 0
    for k in range(len(sizes)):  # small-loop(the records)
        if sizes[k] < 1:
            raise Error("ValueError: mojolearn.io.fortran_write: a record holds one array at least, got " + String(sizes[k]))
        held += sizes[k]
    if held != len(arrays):
        raise Error("ValueError: mojolearn.io.fortran_write: arrays_per_record counts " + String(held) + " arrays of " + String(len(arrays)))
    var file = List[UInt8]()
    var next = 0
    for k in range(len(sizes)):  # driver-loop: over the records, in order
        var body = List[UInt8]()
        for _ in range(sizes[k]):  # small-loop(the record's arrays)
            ref x = arrays[next]
            next += 1
            var numbers = Numbers(x.dtype, mark.big, x.count())
            var bytes = fn_lent[DType.uint8](x.address, numbers.count * numbers.item())
            if mark.big and numbers.word() > 1:
                var own = List[UInt8](capacity=max(len(bytes), 1))
                own.extend(bytes)
                var turned = mat_stored_bytes(own, 0, len(bytes) // numbers.word(), numbers.word(), True)
                body.extend(Span(turned)[0 : len(bytes)])
            else:
                body.extend(bytes)
        var at = 0
        while True:  # small-loop(the record's pieces: one but past 2 GiB)
            var here = min(len(body) - at, _PIECE) if mark.item() == 4 else len(body)
            var more = at + here < len(body)
            _put_mark(file, -here if more else here, mark)
            file.extend(Span(body)[at : at + here])
            _put_mark(file, -here if at > 0 else here, mark)
            at += here
            if not more:
                break
    return file^
