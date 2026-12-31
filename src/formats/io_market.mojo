# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MATRIX MARKET FILES (scipy.io's mmread, mminfo and mmwrite), by the format's public description (NIST, R. F. Boisvert, R. Pozo
and K. A. Remington, 1996).

THE FILE. A first line `%%MatrixMarket matrix <format> <field> <symmetry>`, comment lines that start with %, a line of sizes,
then the numbers. `coordinate`: rows, columns, entries, and a line `row column value` an entry, counted from 1. `array`: rows,
columns, and the values, a column after another. A symmetric, skew-symmetric or hermitian matrix has its lower triangle alone,
a skew one without its diagonal.

READING cuts the numbers into parts at line ends, a task a part over the host's cores, joined in the file's order; the entries
become a CSR matrix as the sparse constructors make one (formats/sparse_make_run.mojo). WRITING makes the lines of a part of the
entries, or of some columns, a task. The bytes depend on nothing but the numbers. No state."""
from std.memory import bitcast
from core.float_text import numpy_scalar_text
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FN_I64, FnArray
from core.host_column import host_items
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.result_array import result_shaped
from core.result_words import result_bytes
from formats.io_words import (
    IoAnswer, io_blank, io_cuts, io_joined, io_line_end, io_number_e, io_number_text, io_whole, io_whole_text, io_words_of,
)
from formats.sparse_make_run import Entries, SP_CSC, SP_CSR, make_from
from formats.sparse_matrix import _dtype_of, _entries, words_field
from formats.sparse_values import values_dtype_is_real, words_given
from formats.svmlight import svm_number

comptime MM_REAL = 0
comptime MM_COMPLEX = 1
comptime MM_PATTERN = 2
comptime MM_INTEGER = 3

comptime MM_GENERAL = 0
comptime MM_SYMMETRIC = 1
comptime MM_SKEW = 2
comptime MM_HERMITIAN = 3
#: the writer's two that find it: 'AUTO' for a matrix below 100 by 100, None for any
comptime MM_AUTO = 4
comptime MM_FOUND = 5

comptime _MINUS = UInt64(1) << 63
comptime _I32_MOST = 2147483647
#: the entries of one task of the writer
comptime _WRITTEN = 1 << 14


def _refused(text: String) -> Error:
    return Error("ValueError: mojolearn.io.mmread: " + text)


def field_name(field: Int) -> String:
    if field == MM_COMPLEX:
        return "complex"
    if field == MM_PATTERN:
        return "pattern"
    return "integer" if field == MM_INTEGER else "real"


def symmetry_name(symmetry: Int) -> String:
    if symmetry == MM_SYMMETRIC:
        return "symmetric"
    if symmetry == MM_SKEW:
        return "skew-symmetric"
    return "hermitian" if symmetry == MM_HERMITIAN else "general"


struct MarketHead(Movable):
    """What the lines before the numbers say, and where the numbers begin."""
    var coordinate: Bool
    var field: Int
    var symmetry: Int
    var rows: Int
    var cols: Int
    #: the entries of a coordinate file, rows * cols of an array
    var entries: Int
    var body: Int

    def __init__(out self, data: List[UInt8]) raises:
        var stop = len(data)
        var end = io_line_end(data, 0, stop)
        var words = io_words_of(data, 0, end)
        if len(words) == 0 or words[0].lower() != "%%matrixmarket":
            raise _refused("the first line is not '%%MatrixMarket matrix <format> <field> <symmetry>'")
        if len(words) != 5:
            raise _refused("the first line has " + String(len(words)) + " words, not 5")
        if words[1].lower() != "matrix":
            raise _refused("the file holds a '" + words[1] + "'; matrices are read")
        var format = words[2].lower()
        var field = words[3].lower()
        var symmetry = words[4].lower()
        if format != "coordinate" and format != "array":
            raise _refused("the format '" + format + "' is not coordinate or array")
        self.coordinate = format == "coordinate"
        if field == "real" or field == "double":
            self.field = MM_REAL
        elif field == "complex":
            self.field = MM_COMPLEX
        elif field == "pattern" and self.coordinate:
            self.field = MM_PATTERN
        elif field == "integer" or field == "unsigned-integer":
            self.field = MM_INTEGER
        else:
            raise _refused("the field '" + field + "' is not one of a matrix in the format " + format)
        if symmetry == "general":
            self.symmetry = MM_GENERAL
        elif symmetry == "symmetric":
            self.symmetry = MM_SYMMETRIC
        elif symmetry == "skew-symmetric":
            self.symmetry = MM_SKEW
        elif symmetry == "hermitian":
            self.symmetry = MM_HERMITIAN
        else:
            raise _refused("the symmetry '" + symmetry + "' is not general, symmetric, skew-symmetric or hermitian")
        var sizes = List[String]()
        while len(sizes) == 0:  # small-loop(the comment lines)
            if end >= stop:
                raise _refused("the file ends before its line of sizes")
            var start = end + 1
            end = io_line_end(data, start, stop)
            if start < stop and data[start] == UInt8(37):
                continue
            sizes = io_words_of(data, start, end)
        if len(sizes) != (3 if self.coordinate else 2):
            raise _refused("the line of sizes has " + String(len(sizes)) + " numbers, not " + ("3" if self.coordinate else "2"))
        self.rows = io_whole_text(sizes[0], "the count of rows")
        self.cols = io_whole_text(sizes[1], "the count of columns")
        if self.rows < 0 or self.cols < 0 or self.rows > _I32_MOST or self.cols > _I32_MOST:
            raise _refused("the sizes " + sizes[0] + " and " + sizes[1] + " are no matrix's")
        self.entries = io_whole_text(sizes[2], "the count of entries") if self.coordinate else self.rows * self.cols
        # an entry takes at least four bytes, "1 1\n"; a value two
        if self.entries < 0 or (self.coordinate and self.entries > stop):
            raise _refused("the file is too short for its " + String(self.entries) + " entries")
        if self.symmetry != MM_GENERAL and self.rows != self.cols:
            raise _refused("a matrix of " + String(self.rows) + " rows and " + String(self.cols) + " columns is not "
                           + symmetry_name(self.symmetry))
        self.body = min(end + 1, stop)


# ---------------------------------------------------------------- reading


struct _Part(Copyable, Movable):
    """The numbers of one part of the file: float64 bits, or int64's of an integer file; a complex value is two."""
    var row: List[Int32]
    var col: List[Int32]
    var value: List[UInt64]
    var refusal: String

    def __init__(out self):
        self.row = List[Int32]()
        self.col = List[Int32]()
        self.value = List[UInt64]()
        self.refusal = String()


def _value_word(data: List[UInt8], start: Int, stop: Int, integer: Bool) raises -> UInt64:
    if integer:
        return Int64(io_whole(data, start, stop)).cast[DType.uint64]()
    return bitcast[DType.uint64](svm_number(data, start, stop))


def _read_part(data: List[UInt8], start: Int, stop: Int, head: MarketHead) raises -> _Part:
    var part = _Part()
    var integer = head.field == MM_INTEGER
    var places = 2 if head.coordinate else 0
    var values = 0 if head.field == MM_PATTERN else (2 if head.field == MM_COMPLEX else 1)
    var at = start
    while at < stop:  # native data loop (this part's lines)
        var end = io_line_end(data, at, stop)
        var i = at
        var word = 0
        while True:  # small-loop(a line's words)
            while i < end and io_blank(data[i]):  # small-loop(the blanks)
                i += 1
            if i >= end or (word == 0 and data[i] == UInt8(37)):  # (a comment among the numbers)
                break
            var first = i
            while i < end and not io_blank(data[i]):  # small-loop(a word)
                i += 1
            if word < places:
                var k = io_whole(data, first, i)
                if k < 1 or k > (head.rows if word == 0 else head.cols):
                    raise _refused("the place " + String(k) + " is outside a matrix of " + String(head.rows) + " rows and "
                                   + String(head.cols) + " columns")
                if word == 0:
                    part.row.append(Int32(k - 1))
                else:
                    part.col.append(Int32(k - 1))
            elif word < places + values:
                part.value.append(_value_word(data, first, i, integer))
            else:
                raise _refused("a line has more than " + String(places + values) + " numbers")
            word += 1
        if word != 0 and word != places + values:
            raise _refused("a line has " + String(word) + " numbers, not " + String(places + values))
        at = end + 1
    return part^


def _numbers(data: List[UInt8], head: MarketHead) raises -> _Part:
    """The file's numbers, in its order."""
    var stop = len(data)
    var cuts = io_cuts(data, head.body, stop)
    var count = len(cuts) - 1
    var parts = List[_Part](length=max(count, 1), fill=_Part())

    def one(t: Int) {mut parts, imm data, imm cuts, imm head}:
        try:
            parts[t] = _read_part(data, cuts[t], cuts[t + 1], head)
        except problem:
            parts[t].refusal = String(problem)

    host_items(one, count, stop - head.body)
    for t in range(count):  # driver-loop: over the parts
        if parts[t].refusal.byte_length() > 0:
            raise Error(parts[t].refusal)
    var all = _Part()
    swap(all, parts[0])
    for t in range(1, count):  # driver-loop: over the parts
        all.row.extend(Span(parts[t].row))
        all.col.extend(Span(parts[t].col))
        all.value.extend(Span(parts[t].value))
    return all^


@always_inline
def _mirrored(word: UInt64, field: Int, symmetry: Int) -> UInt64:
    """The entry above the diagonal of the one below it."""
    if symmetry != MM_SKEW:
        return word
    return UInt64(0) - word if field == MM_INTEGER else word ^ _MINUS


def _coordinate(mut answer: IoAnswer, data: List[UInt8], head: MarketHead) raises:
    var read_ = _numbers(data, head)
    var n = len(read_.row)
    if n != head.entries:
        raise _refused("the file has " + String(n) + " entries, not the " + String(head.entries) + " it states")
    var entries = Entries(head.rows, head.cols, head.field != MM_INTEGER)
    swap(entries.row, read_.row)
    swap(entries.col, read_.col)
    if head.field == MM_COMPLEX:
        _complex_coordinate(answer, entries, read_.value, head.symmetry)
        return
    swap(entries.value, read_.value)
    if head.field == MM_PATTERN:
        entries.value = List[UInt64](length=n, fill=bitcast[DType.uint64](Float64(1)))
    if head.symmetry != MM_GENERAL:
        for k in range(n):  # the entries off the diagonal once more (each appended behind the last)
            if entries.row[k] != entries.col[k]:
                entries.row.append(entries.col[k])
                entries.col.append(entries.row[k])
                entries.value.append(_mirrored(entries.value[k], head.field, head.symmetry))
    answer.matrix("a", entries)


def _complex_coordinate(mut answer: IoAnswer, mut entries: Entries, pairs: List[UInt64], symmetry: Int) raises:
    """The matrix of the places in `entries` and of `pairs`, a real and an imaginary part each."""
    var n = len(entries.row)
    var imaginary = List[UInt64](capacity=n)
    for k in range(n):  # the parts, each to its own line
        entries.value.append(pairs[2 * k])
        imaginary.append(pairs[2 * k + 1])
    if symmetry != MM_GENERAL:
        for k in range(n):  # the entries off the diagonal once more (each appended behind the last)
            if entries.row[k] != entries.col[k]:
                entries.row.append(entries.col[k])
                entries.col.append(entries.row[k])
                entries.value.append(_mirrored(pairs[2 * k], MM_COMPLEX, symmetry))
                imaginary.append(pairs[2 * k + 1] if symmetry == MM_SYMMETRIC else pairs[2 * k + 1] ^ _MINUS)
    answer.complex_matrix("a", entries, imaginary^)


def _array(mut answer: IoAnswer, data: List[UInt8], head: MarketHead) raises:
    var read_ = _numbers(data, head)
    var wide = 2 if head.field == MM_COMPLEX else 1
    var rows = head.rows
    var cols = head.cols
    var skew = head.symmetry == MM_SKEW
    var expected = rows * cols
    if head.symmetry != MM_GENERAL:
        expected = rows * (rows - 1) // 2 if skew else rows * (rows + 1) // 2
    if len(read_.value) != wide * expected:
        raise _refused("the file has " + String(len(read_.value) // wide) + " values, not the " + String(expected)
                       + " of its sizes and its symmetry")
    var words = List[UInt64](length=wide * rows * cols, fill=UInt64(0))
    var field = head.field
    var symmetry = head.symmetry

    def one(j: Int) {mut words, imm read_, imm wide, imm rows, imm cols, imm skew, imm field, imm symmetry}:
        if symmetry == MM_GENERAL:
            for i in range(rows):  # column j
                for w in range(wide):  # small-loop(a value's words)
                    words[wide * (i * cols + j) + w] = read_.value[wide * (j * rows + i) + w]
            return
        # the values of the columns before j: rows, rows - 1, .. of them, one less each without the diagonal
        var at = j * (rows - 1 if skew else rows) - j * (j - 1) // 2
        for i in range(j + 1 if skew else j, rows):  # column j's part of the lower triangle, and row j's of the upper
            for w in range(wide):  # small-loop(a value's words)
                var word = read_.value[wide * at + w]
                words[wide * (i * cols + j) + w] = word
                if i != j:
                    var conjugate = symmetry == MM_HERMITIAN and w == 1
                    words[wide * (j * cols + i) + w] = word ^ _MINUS if conjugate else _mirrored(word, field, symmetry)
            at += 1

    host_items(one, cols, 2 * wide * rows * cols)
    if wide == 2:
        answer.put(result_shaped(String("a"), FN_C128, [rows, cols], result_bytes(words.unsafe_ptr(), len(words))))
        return
    answer.put(words_field(words, [rows, cols], FN_I64 if field == MM_INTEGER else FN_F64, String("a")))


def market_read(mut answer: IoAnswer, data: List[UInt8]) raises:
    """mmread: `a`, the CSR parts of a coordinate file's matrix, or an array."""
    var head = MarketHead(data)
    if head.coordinate:
        _coordinate(answer, data, head)
    else:
        _array(answer, data, head)


def market_info(mut answer: IoAnswer, data: List[UInt8]) raises:
    """mminfo's six answers."""
    var head = MarketHead(data)
    answer.whole("rows", head.rows)
    answer.whole("cols", head.cols)
    answer.whole("entries", head.entries)
    answer.text("format", "coordinate" if head.coordinate else "array")
    answer.text("field", field_name(head.field))
    answer.text("symmetry", symmetry_name(head.symmetry))


# ---------------------------------------------------------------- writing


def _same(a: List[Int32], b: List[Int32]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(ends at the first difference)
        if a[k] != b[k]:
            return False
    return True


def _found_symmetry(entries: Entries) raises -> Int:
    """The symmetry of a real matrix's values: it beside its transpose, both by rows."""
    if entries.rows != entries.cols:
        return MM_GENERAL
    var a = make_from(entries, SP_CSR)
    var b = make_from(entries, SP_CSC)  # by columns: the rows of the transpose
    if not _same(a.indptr, b.indptr) or not _same(a.indices, b.indices):
        return MM_GENERAL
    var even = True
    var odd = True
    for k in range(len(a.data)):  # small-loop(ends when neither is left)
        if entries.real:
            var x = bitcast[DType.float64](a.data[k])
            var y = bitcast[DType.float64](b.data[k])
            even = even and x == y
            odd = odd and x == -y
        else:
            even = even and a.data[k] == b.data[k]
            odd = odd and a.data[k] == UInt64(0) - b.data[k]
        if not even and not odd:
            return MM_GENERAL
    return MM_SYMMETRIC if even else MM_SKEW


struct NumbersWritten(Copyable, Movable):
    """How a value is written: as an integer, in the fewest digits, or with `digits` of them. (Read by formats/io_arff.mojo too.)"""
    var field: Int
    var integer: Bool
    var single: Bool
    var digits: Int

    def __init__(out self, field: Int, integer: Bool, single: Bool, digits: Int):
        self.field = field
        self.integer = integer
        self.single = single
        self.digits = digits

    def one(self, x: Float64) -> String:
        if self.digits > 0:
            return io_number_e(x, self.digits)
        if self.single and x != Float64(Int(x) if x > -1.0e7 and x < 1.0e7 else 0):
            return numpy_scalar_text(x, 4, 1.0e16)
        return io_number_text(x)

    def text(self, word: UInt64) -> String:
        """A real or an integer value in the file's field."""
        if self.integer:
            var whole = Int(word.cast[DType.int64]())
            if self.field == MM_INTEGER:
                return String(whole)
            return self.one(Float64(whole)) + (" 0" if self.field == MM_COMPLEX else "")
        var x = bitcast[DType.float64](word)
        if self.field == MM_INTEGER:
            return String(Int(x))
        return self.one(x) + (" 0" if self.field == MM_COMPLEX else "")


def _head_text(coordinate: Bool, field: Int, symmetry: Int, comment: String) -> String:
    var text = String("%%MatrixMarket matrix ") + ("coordinate " if coordinate else "array ") + field_name(field) + " "
    text += symmetry_name(symmetry) + "\n"
    for line in comment.split("\n"):  # small-loop(the comment's lines)
        text += "%" + String(line) + "\n"
    return text


def _below(entries: Entries, symmetry: Int) -> Entries:
    """The entries a file of the symmetry holds: the lower triangle."""
    var kept = Entries(entries.rows, entries.cols, entries.real)
    for k in range(entries.count()):  # small-loop(once a file: a pass that keeps the lower triangle)
        if entries.row[k] > entries.col[k] or (entries.row[k] == entries.col[k] and symmetry != MM_SKEW):
            kept.row.append(entries.row[k])
            kept.col.append(entries.col[k])
            kept.value.append(entries.value[k])
    return kept^


def _write_sparse(kept: Entries, numbers: NumbersWritten, symmetry: Int, comment: String) raises -> List[UInt8]:
    """The file of the entries `kept`."""
    var n = kept.count()
    var parts = (n + _WRITTEN - 1) // _WRITTEN
    var texts = List[String](length=parts + 1, fill=String())
    texts[0] = _head_text(True, numbers.field, symmetry, comment) + String(kept.rows) + " " + String(kept.cols) + " " + String(n) + "\n"

    def one(t: Int) {mut texts, imm kept, imm numbers, imm n}:
        var text = String()
        for k in range(t * _WRITTEN, min((t + 1) * _WRITTEN, n)):  # this part's entries
            text += String(Int(kept.row[k]) + 1) + " " + String(Int(kept.col[k]) + 1)
            if numbers.field != MM_PATTERN:
                text += " " + numbers.text(kept.value[k])
            text += "\n"
        texts[t + 1] = text^

    host_items(one, parts, 64 * n)
    return io_joined(texts)


def _write_dense(words: List[UInt64], rows: Int, cols: Int, pairs: Bool, numbers: NumbersWritten, symmetry: Int,
                 comment: String) -> List[UInt8]:
    var texts = List[String](length=cols + 1, fill=String())
    texts[0] = _head_text(False, numbers.field, symmetry, comment) + String(rows) + " " + String(cols) + "\n"

    def one(j: Int) {mut texts, imm words, imm rows, imm cols, imm pairs, imm numbers, imm symmetry}:
        var text = String()
        var first = 0 if symmetry == MM_GENERAL else (j + 1 if symmetry == MM_SKEW else j)
        for i in range(first, rows):  # column j
            var at = i * cols + j
            if pairs:
                text += numbers.one(bitcast[DType.float64](words[2 * at])) + " "
                text += numbers.one(bitcast[DType.float64](words[2 * at + 1])) + "\n"
            else:
                text += numbers.text(words[at]) + "\n"
        texts[j + 1] = text^

    host_items(one, cols, 64 * rows * cols)
    return io_joined(texts)


def _pairs_symmetry(words: List[UInt64], rows: Int, cols: Int) -> Int:
    """The symmetry of a dense complex matrix."""
    if rows != cols:
        return MM_GENERAL
    var even = True
    var odd = True
    var hermitian = True
    for i in range(rows):  # small-loop(ends at the row where none is left)
        for j in range(i + 1):  # small-loop(the row's part of the lower triangle)
            var re = bitcast[DType.float64](words[2 * (i * cols + j)])
            var im = bitcast[DType.float64](words[2 * (i * cols + j) + 1])
            var re_ = bitcast[DType.float64](words[2 * (j * cols + i)])
            var im_ = bitcast[DType.float64](words[2 * (j * cols + i) + 1])
            even = even and re == re_ and im == im_
            odd = odd and re == -re_ and im == -im_
            hermitian = hermitian and re == re_ and im == -im_
        if not even and not odd and not hermitian:
            return MM_GENERAL
    return MM_SYMMETRIC if even else (MM_SKEW if odd else MM_HERMITIAN)


def _stated(symmetry: Int, rows: Int, cols: Int) raises -> Int:
    """A symmetry the caller states: a matrix that is not square has none. (Whether the values have it is not looked at, as in
    SciPy: the file holds the lower triangle.)"""
    if symmetry != MM_GENERAL and rows != cols:
        raise Error("ValueError: mojolearn.io.mmwrite: a matrix of " + String(rows) + " rows and " + String(cols)
                    + " columns is not " + symmetry_name(symmetry))
    return symmetry


def market_write(a: FnArray, comment: String, field: Int, digits: Int, symmetry: Int) raises -> List[UInt8]:
    """mmwrite's bytes. `field` -1: the values' own; `digits` 0: the fewest that read back."""
    var sparse = (a.dtype & MEMBER_LAYOUT_SPARSE) != 0
    var rows = a.dims[0]
    var cols = a.dims[1]
    var found = symmetry == MM_FOUND or (symmetry == MM_AUTO and rows < 100 and cols < 100)
    var given = a.dtype & 255
    if given == FN_C64 or given == FN_C128:
        if sparse:
            raise Error("NotImplementedError: mojolearn.io.mmwrite: a sparse matrix holds real numbers; give a complex matrix as "
                        + "an array")
        if field != -1 and field != MM_COMPLEX and field != MM_PATTERN:
            raise Error("ValueError: mojolearn.io.mmwrite: complex values are written with the field 'complex', not '"
                        + field_name(field) + "'")
        var words = words_given(a.address, FN_F32 if given == FN_C64 else FN_F64, 2 * rows * cols, FN_F64)
        var kind = _pairs_symmetry(words, rows, cols) if found else (MM_GENERAL if symmetry == MM_AUTO else _stated(symmetry, rows, cols))
        return _write_dense(words, rows, cols, True, NumbersWritten(MM_COMPLEX, False, given == FN_C64, digits), kind, comment)
    var held = _dtype_of(a, "mmwrite")
    var entries = _entries(a, held, "mmwrite")
    var kind = _found_symmetry(entries) if found else (MM_GENERAL if symmetry == MM_AUTO else _stated(symmetry, rows, cols))
    if kind == MM_HERMITIAN:
        kind = MM_SYMMETRIC  # (real values: the same matrices)
    var integer = not values_dtype_is_real(held)
    var written = field
    if field == -1 or (field == MM_PATTERN and not sparse):
        written = MM_INTEGER if integer else MM_REAL
    var numbers = NumbersWritten(written, integer, held == FN_F32, digits)
    if sparse and kind == MM_GENERAL:
        return _write_sparse(entries, numbers, kind, comment)
    if sparse:
        return _write_sparse(_below(entries, kind), numbers, kind, comment)
    var words = words_given(a.address, given, rows * cols, FN_I64 if integer else FN_F64)
    return _write_dense(words, rows, cols, False, numbers, kind, comment)
