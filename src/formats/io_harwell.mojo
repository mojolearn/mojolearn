# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HARWELL-BOEING FILES (scipy.io's hb_read and hb_write), by the format's public description (I. S. Duff, R. G. Grimes and J. G.
Lewis, Users' Guide for the Harwell-Boeing Sparse Matrix Collection, 1992).

THE FILE. A title of 72 characters and a key of 8; the counts of lines of the whole, the pointers, the row numbers, the values and
the right-hand sides; the type (R real, I integer, P pattern; U or R general, S symmetric, Z skew; A assembled), rows, columns,
entries and 0; the three Fortran formats; then the columns' starts, the rows and the values, counted from 1, in fields of the
formats' width. A number is read from its field, so numbers that touch are read right.

SERVED BEYOND SciPy: a symmetric and a skew matrix, whose file holds the lower triangle, and a pattern. A complex or an unassembled
matrix and right-hand sides are refused. A line is short and the numbers of a block are independent: each is found by its line and
its field, over the host's cores. No state."""
from std.memory import bitcast
from core.fn_entry_kit import FnArray
from core.host_column import host_items
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from formats.io_words import IoAnswer, io_blank, io_joined, io_line_end, io_number_e, io_padded, io_text, io_whole, io_whole_text, io_words_of
from formats.sparse_make_run import Entries, SP_CSC, make_from
from formats.sparse_matrix import _dtype_of, _entries
from formats.sparse_values import values_dtype_is_real
from formats.svmlight import svm_number

comptime _MINUS = UInt64(1) << 63
comptime _I32_MOST = 2147483647
comptime _LINE_WIDTH = 80
#: a float64 as -d.dddddddddddddddde+ddd with a blank before it
comptime _REAL_WIDTH = 25
comptime _REAL_PLACES = 16


def _refused(text: String) -> Error:
    return Error("ValueError: mojolearn.io.hb_read: " + text)


struct _Field(Copyable, Movable):
    """A Fortran format: how many numbers a line has, a field's width, and whether they are integers; (10I8), (3E25.16)."""
    var repeat: Int
    var width: Int
    var integer: Bool

    def __init__(out self, format: String) raises:
        var bytes = format.as_bytes()
        self.repeat = 0
        self.width = 0
        self.integer = False
        var kind = 0
        var scale = False
        for k in range(len(bytes)):  # small-loop(a format's characters)
            var c = Int(bytes[k])
            if c >= 97 and c <= 122:
                c -= 32
            if c >= 48 and c <= 57:
                if kind == 0:
                    self.repeat = 10 * self.repeat + c - 48
                else:
                    self.width = 10 * self.width + c - 48
            elif c == 80 and kind == 0:  # a scale, 1P: what follows is the count
                self.repeat = 0
                scale = True
            elif c == 73 or c == 69 or c == 68 or c == 70 or c == 71:  # I E D F G
                if kind != 0:
                    break
                kind = c
                self.integer = c == 73
            elif c == 46 and kind != 0:  # the places behind the point
                break
            elif c != 40 and c != 41 and c != 44 and c != 32:
                raise _refused("the format '" + format + "' is not read")
        if self.repeat == 0:
            self.repeat = 1
        if kind == 0 or self.width < 1 or self.width > 1000 or self.repeat > 1000 or (scale and kind == 70):
            raise _refused("the format '" + format + "' is not read")


struct _Lines(Movable):
    """Where each line of the file begins, and the file's end."""
    var starts: List[Int]

    def __init__(out self, data: List[UInt8]):
        self.starts = [0]
        var stop = len(data)
        var at = 0
        while at < stop:  # native data loop (the line ends, one pass)
            at = io_line_end(data, at, stop) + 1
            self.starts.append(min(at, stop))


def _place(lines: _Lines, first: Int, field: _Field, k: Int) -> Int:
    """Where field k of the block that begins at line `first` stands."""
    return lines.starts[first + k // field.repeat] + (k % field.repeat) * field.width


def _block_reaches(data: List[UInt8], lines: _Lines, first: Int, field: _Field, count: Int, what: String) raises:
    """Whether the block has the lines its numbers take."""
    if count > 0 and first + (count - 1) // field.repeat >= len(lines.starts) - 1:
        raise _refused("the file ends inside " + what)


def _wholes(data: List[UInt8], lines: _Lines, first: Int, field: _Field, count: Int, what: String, most: Int) raises -> List[Int32]:
    """`count` integers from 1 to `most`, counted from 0."""
    _block_reaches(data, lines, first, field, count, what)
    var got = List[Int32](length=count, fill=Int32(0))
    var bad = List[Bool](length=(count + 65535) // 65536, fill=False)

    def part(t: Int) {mut got, mut bad, imm data, imm lines, imm first, imm field, imm count, imm most}:
        for k in range(t * 65536, min((t + 1) * 65536, count)):  # this part's numbers
            var at = _place(lines, first, field, k)
            var end = min(at + field.width, len(data))
            while at < end and io_blank(data[at]):  # small-loop(a field's blanks)
                at += 1
            while end > at and io_blank(data[end - 1]):  # small-loop(a field's blanks)
                end -= 1
            var x = 0
            try:
                x = io_whole(data, at, end)
            except:
                x = 0
            if x < 1 or x > most:
                bad[t] = True
                return
            got[k] = Int32(x - 1)

    host_items(part, len(bad), 16 * count)
    for t in range(len(bad)):  # small-loop(a verdict a part)
        if bad[t]:
            raise _refused(what + " hold a number that is not one of 1 to " + String(most))
    return got^


def _values(data: List[UInt8], lines: _Lines, first: Int, field: _Field, count: Int) raises -> List[UInt64]:
    """`count` values: float64 bits, or int64's of an integer file."""
    _block_reaches(data, lines, first, field, count, "the values")
    var got = List[UInt64](length=count, fill=UInt64(0))
    var bad = List[Bool](length=(count + 65535) // 65536, fill=False)

    def part(t: Int) {mut got, mut bad, imm data, imm lines, imm first, imm field, imm count}:
        for k in range(t * 65536, min((t + 1) * 65536, count)):  # this part's numbers
            var at = _place(lines, first, field, k)
            var end = min(at + field.width, len(data))
            var word = List[UInt8](capacity=field.width)
            for i in range(at, end):  # small-loop(a field's characters: Fortran's D exponent as an E)
                if not io_blank(data[i]):
                    word.append(UInt8(69) if data[i] == UInt8(68) or data[i] == UInt8(100) else data[i])
            try:
                if field.integer:
                    got[k] = Int64(io_whole(word, 0, len(word))).cast[DType.uint64]()
                else:
                    got[k] = bitcast[DType.uint64](svm_number(word, 0, len(word)))
            except:
                bad[t] = True
                return

    host_items(part, len(bad), 32 * count)
    for t in range(len(bad)):  # small-loop(a verdict a part)
        if bad[t]:
            raise _refused("the values hold a field that is no number")
    return got^


def harwell_read(mut answer: IoAnswer, data: List[UInt8]) raises:
    """hb_read: the CSR matrix `data`."""
    var lines = _Lines(data)
    if len(lines.starts) < 6:
        raise _refused("the file has fewer than the 4 lines of a header")
    var counts = io_words_of(data, lines.starts[1], lines.starts[2])
    var sizes = io_words_of(data, lines.starts[2], lines.starts[3])
    var formats = io_words_of(data, lines.starts[3], lines.starts[4])
    if len(counts) < 4 or len(sizes) < 4 or len(formats) < 2:
        raise _refused("the header is not a Harwell-Boeing file's")
    if len(counts) > 4 and io_whole_text(counts[4], "the count of the right-hand sides' lines") != 0:
        raise _refused("Only files without right hand side supported for now.")
    var kind = sizes[0].upper()
    if kind.byte_length() != 3:
        raise _refused("the matrix type '" + kind + "' is not three letters")
    var letters = kind.as_bytes()
    var value_kind = Int(letters[0])
    var structure = Int(letters[1])
    if value_kind != 82 and value_kind != 73 and value_kind != 80:  # R I P
        raise _refused("Only real or integer matrices supported for now (detected " + kind + ")")
    if structure != 85 and structure != 82 and structure != 83 and structure != 90:  # U R S Z
        raise _refused("the structure of the matrix type " + kind + " is not read")
    if Int(letters[2]) != 65:
        raise _refused("Only assembled matrices supported for now")
    var pointer_lines = io_whole_text(counts[1], "the count of the pointers' lines")
    var index_lines = io_whole_text(counts[2], "the count of the row numbers' lines")
    var rows = io_whole_text(sizes[1], "the count of rows")
    var cols = io_whole_text(sizes[2], "the count of columns")
    var n = io_whole_text(sizes[3], "the count of entries")
    if rows < 0 or cols < 0 or n < 0 or rows > _I32_MOST or cols > _I32_MOST or n > len(data) or cols > len(data):
        raise _refused("the header's sizes are no matrix of this file")
    if (structure == 83 or structure == 90) and rows != cols:
        raise _refused("a matrix of " + String(rows) + " rows and " + String(cols) + " columns has no triangle to mirror")
    if pointer_lines < 0 or index_lines < 0:
        raise _refused("the header's counts of lines are not a file's")
    var starts = _wholes(data, lines, 4, _Field(formats[0]), cols + 1, "the pointers", n + 1)
    if starts[0] != 0 or Int(starts[cols]) != n:
        raise _refused("the pointers do not run from 1 to the count of entries and 1")
    var entries = Entries(rows, cols, value_kind != 73)
    entries.row = _wholes(data, lines, 4 + pointer_lines, _Field(formats[1]), n, "the row numbers", rows)
    entries.col = List[Int32](length=n, fill=Int32(0))
    for j in range(cols):  # the column of each entry
        if starts[j + 1] < starts[j]:
            raise _refused("the pointers fall at column " + String(j + 1))
        for k in range(Int(starts[j]), Int(starts[j + 1])):  # small-loop(a column's entries)
            entries.col[k] = Int32(j)
    if value_kind == 80:
        entries.value = List[UInt64](length=n, fill=bitcast[DType.uint64](Float64(1)))
    else:
        if len(formats) < 3:
            raise _refused("the header has no format of the values")
        var field = _Field(formats[2])
        if field.integer != (value_kind == 73):
            raise _refused("Inconsistency between matrix type " + kind + " and value type " + formats[2])
        entries.value = _values(data, lines, 4 + pointer_lines + index_lines, field, n)
    if structure == 83 or structure == 90:
        for k in range(n):  # the entries off the diagonal once more
            if entries.row[k] != entries.col[k]:
                entries.row.append(entries.col[k])
                entries.col.append(entries.row[k])
                var word = entries.value[k]
                if structure == 90:
                    word = word ^ _MINUS if entries.real else UInt64(0) - word
                entries.value.append(word)
    answer.matrix("data", entries)


# ---------------------------------------------------------------- writing


def _digits(x: Int) -> Int:
    return String(x).byte_length()


def _lines_of(count: Int, repeat: Int) -> Int:
    return (count + repeat - 1) // repeat


def _block(texts: List[String], width: Int, repeat: Int) -> String:
    """The numbers of a block, `repeat` a line, each in its field."""
    var text = String()
    for k in range(len(texts)):  # small-loop(the numbers of one block's part)
        text += io_padded(texts[k], width)
        if k % repeat == repeat - 1 or k == len(texts) - 1:
            text += "\n"
    return text


def harwell_write(a: FnArray, title: String, key: String) raises -> List[UInt8]:
    """hb_write's bytes."""
    if title.byte_length() > 72:
        raise Error("ValueError: mojolearn.io.hb_write: title cannot be > 72 characters")
    if key.byte_length() > 8:
        raise Error("ValueError: mojolearn.io.hb_write: key cannot be > 8 characters")
    if title.find("\n") >= 0 or key.find("\n") >= 0:
        raise Error("ValueError: mojolearn.io.hb_write: a title and a key are one line")
    var dtype = _dtype_of(a, "hb_write")
    var entries = _entries(a, dtype, "hb_write")
    var real = values_dtype_is_real(dtype)
    var made = make_from(entries, SP_CSC)
    var n = len(made.indices)
    var pointer_width = _digits(n + 1) + 1
    var index_width = _digits(max(made.rows, 1)) + 1
    var value_width = _REAL_WIDTH
    if not real:
        value_width = 2
        for k in range(n):  # small-loop(the widest of the integers: one pass)
            value_width = max(value_width, _digits(Int(made.data[k].cast[DType.int64]())) + 1)
    var pointers_a_line = max(_LINE_WIDTH // pointer_width, 1)
    var indices_a_line = max(_LINE_WIDTH // index_width, 1)
    var values_a_line = max(_LINE_WIDTH // value_width, 1)
    var lines: List[Int] = [_lines_of(made.cols + 1, pointers_a_line), _lines_of(n, indices_a_line), _lines_of(n, values_a_line)]
    var head = io_padded(title, 72, True) + io_padded(key, 8, True) + "\n"
    head += io_padded(String(lines[0] + lines[1] + lines[2]), 14)
    for k in range(3):  # small-loop(the three blocks)
        head += io_padded(String(lines[k]), 14)
    head += "\n" + io_padded(String("RUA") if real else String("IUA"), 14, True) + io_padded(String(made.rows), 14)
    head += io_padded(String(made.cols), 14) + io_padded(String(n), 14) + io_padded(String(0), 14) + "\n"
    head += io_padded("(" + String(pointers_a_line) + "I" + String(pointer_width) + ")", 16, True)
    head += io_padded("(" + String(indices_a_line) + "I" + String(index_width) + ")", 16, True)
    if real:
        head += io_padded("(" + String(values_a_line) + "E" + String(value_width) + "." + String(_REAL_PLACES) + ")", 20, True)
    else:
        head += io_padded("(" + String(values_a_line) + "I" + String(value_width) + ")", 20, True)
    head += "\n"
    # each block in parts of whole lines, a task a part
    var part_lines = 4096
    var first_index = _lines_of(lines[0], part_lines)
    var first_value = first_index + _lines_of(lines[1], part_lines)
    var parts = first_value + _lines_of(lines[2], part_lines)
    var texts = List[String](length=parts + 1, fill=String())
    texts[0] = head^

    def one(t: Int) {mut texts, imm made, imm n, imm real, imm part_lines, imm first_index, imm first_value, imm pointer_width, imm index_width, imm value_width, imm pointers_a_line, imm indices_a_line, imm values_a_line}:
        var held = List[String]()
        if t < first_index:
            var size = part_lines * pointers_a_line
            for k in range(t * size, min((t + 1) * size, len(made.indptr))):  # this part's pointers
                held.append(String(Int(made.indptr[k]) + 1))
            texts[t + 1] = _block(held, pointer_width, pointers_a_line)
        elif t < first_value:
            var size = part_lines * indices_a_line
            for k in range((t - first_index) * size, min((t - first_index + 1) * size, n)):  # this part's rows
                held.append(String(Int(made.indices[k]) + 1))
            texts[t + 1] = _block(held, index_width, indices_a_line)
        else:
            var size = part_lines * values_a_line
            for k in range((t - first_value) * size, min((t - first_value + 1) * size, n)):  # this part's values
                if real:
                    held.append(io_number_e(bitcast[DType.float64](made.data[k]), _REAL_PLACES + 1).upper())
                else:
                    held.append(String(Int(made.data[k].cast[DType.int64]())))
            texts[t + 1] = _block(held, value_width, values_a_line)

    host_items(one, parts, 64 * (n + made.cols))
    return io_joined(texts)
