# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE FILE FORMATS OF scipy.io SHARE (formats/io_entry.mojo): a file's bytes from a path or from the caller, a written file to
a path or handed back, an answer's fields, lines and numbers of a text cut over the host's cores, and arrays turned between
row-major and column-major order.

Numbers are read as Python's float() reads them (formats/svmlight.mojo `svm_number`) and written in the shortest digits that
read back to the same float64 (core/float_text.mojo). Host code on every column: a file is host bytes. No state."""
from std.memory import bitcast
from core.float_text import schema_float_e, schema_float_repr
from core.fn_entry_kit import FN_C128, FN_F64, FN_I64, FN_U8, FnArray, fn_lent
from core.host_column import host_items
from core.member_schema_text import schema_parse_int
from core.result_array import ResultArray, ResultNesting, result_notices_append, result_shaped
from core.result_words import result_bytes, result_words
from formats.formats_io import mi_file_unzipped, mi_write_file
from formats.sparse_make_run import Entries, Made, SP_CSR, make_from
from formats.sparse_matrix import words_field

#: the least bytes of one task of a reader: a fixed number, so the parts never follow the cores
comptime IO_PART = 1 << 20


struct IoAnswer(Movable):
    """The fields of one call's RESULT, in the order they are written, and the form of the nested ones."""
    var fields: List[ResultArray]
    var nesting: ResultNesting
    #: the notices of the call and their categories (core/result_array.mojo RESULT_NOTICES)
    var notices: List[String]
    var categories: List[Int]

    def __init__(out self):
        self.fields = List[ResultArray]()
        self.nesting = ResultNesting()
        self.notices = List[String]()
        self.categories = List[Int]()

    def put(mut self, var field: ResultArray):
        self.fields.append(field^)

    def whole(mut self, name: String, value: Int):
        """An int64 number."""
        var one: List[Int64] = [Int64(value)]
        self.fields.append(result_words(name.copy(), one, 0))

    def real(mut self, name: String, value: Float64):
        """A float64 number."""
        var one: List[Float64] = [value]
        self.fields.append(result_words(name.copy(), one, 0))

    def wholes(mut self, name: String, values: List[Int]):
        """A line of int64 numbers."""
        var line = List[Int64](capacity=max(len(values), 1))
        for k in range(len(values)):  # small-loop(a shape, or one row of a listing)
            line.append(Int64(values[k]))
        self.fields.append(result_words(name.copy(), line))

    def text(mut self, name: String, value: String):
        """One text."""
        var one: List[String] = [value.copy()]
        self.texts(name, one, 0)

    def texts(mut self, name: String, values: List[String], rank: Int = 1):
        """Texts, one after another."""
        var data = List[UInt8]()
        for k in range(len(values)):  # small-loop(the texts of one field)
            data.extend(values[k].as_bytes())
            data.append(UInt8(0))
        self.fields.append(ResultArray(name.copy(), _TEXT, rank, len(values), 0, data^))

    def matrix(mut self, name: String, entries: Entries) raises:
        """A sparse matrix from its entries: its CSR parts, sorted, repeated entries summed."""
        var made = make_from(entries, SP_CSR)
        self.fields.append(words_field(made.data, made.data_shape, FN_F64 if entries.real else FN_I64, name + ".data"))
        self._places(name, made)

    def complex_matrix(mut self, name: String, entries: Entries, var imaginary: List[UInt64]) raises:
        """A sparse matrix of complex numbers: `entries` with the real parts, and the imaginary ones in the same order. The two are put
        in order alike, each by the same places."""
        var other = Entries(entries.rows, entries.cols, True)
        other.row = entries.row.copy()
        other.col = entries.col.copy()
        other.value = imaginary^
        var re = make_from(entries, SP_CSR)
        var im = make_from(other, SP_CSR)
        var n = len(re.data)
        var pairs = List[UInt64](length=max(2 * n, 1), fill=UInt64(0))

        def one(k: Int) {mut pairs, imm re, imm im}:
            pairs[2 * k] = re.data[k]
            pairs[2 * k + 1] = im.data[k]

        host_items(one, n, 2 * n)
        self.fields.append(result_shaped(name + ".data", FN_C128, [n], result_bytes(pairs.unsafe_ptr(), 2 * n)))
        self._places(name, re)

    def _places(mut self, name: String, made: Made):
        """A CSR matrix's indices, indptr and shape."""
        self.fields.append(result_words(name + ".indices", made.indices))
        var starts = List[Int64](length=len(made.indptr), fill=Int64(0))

        def one(k: Int) {mut starts, imm made}:
            starts[k] = Int64(Int(made.indptr[k]))

        host_items(one, len(made.indptr), len(made.indptr))
        self.fields.append(result_words(name + ".indptr", starts))
        self.wholes(name + ".shape", [made.rows, made.cols])

    def finished(mut self) -> List[ResultArray]:
        """The fields, with the three that say the nested ones' form and those of the notices."""
        result_notices_append(self.fields, self.notices, self.categories)
        var forms = self.nesting.fields()
        for k in range(len(forms)):  # small-loop(the three nesting fields)
            self.fields.append(forms[k].copy())
        var all = List[ResultArray]()
        swap(all, self.fields)
        return all^


comptime _TEXT = 5  # core/result_array.mojo RESULT_DTYPE_TEXT


# ---------------------------------------------------------------- files


def io_bytes(who: String, path: String, path_given: Bool, content: Int, count: Int) raises -> List[UInt8]:
    """The bytes of the file: read from `path` (a compressed file unpacked), or the caller's `content`."""
    if path_given == (content != 0):
        raise Error("TypeError: mojolearn.io." + who + ": give the file's path, or its bytes as content, not "
                    + ("both" if path_given else "neither"))
    if path_given:
        return mi_file_unzipped(path)
    var given = fn_lent[DType.uint8](content, count)
    var data = List[UInt8](capacity=max(count, 1))
    data.extend(given)
    return data^


def io_store(mut answer: IoAnswer, path: String, path_given: Bool, var data: List[UInt8]) raises:
    """A written file: into `path`, or, with none, as the answer `content`."""
    if path_given:
        mi_write_file(path, data)
        return
    var count = len(data)
    answer.put(result_shaped(String("content"), FN_U8, [count], data^))


# ---------------------------------------------------------------- text


@always_inline
def io_blank(c: UInt8) -> Bool:
    return c == UInt8(32) or (c >= UInt8(9) and c <= UInt8(13))


def io_line_end(data: List[UInt8], start: Int, stop: Int) -> Int:
    """The place of the line end at or after `start`, or `stop`."""
    var i = start
    while i < stop and data[i] != UInt8(10):  # small-loop(one line's bytes)
        i += 1
    return i


def io_text(data: List[UInt8], start: Int, stop: Int) raises -> String:
    """data[start:stop] as a text; bytes that are no UTF-8 are read as Latin-1."""
    var plain = True
    var bytes = List[UInt8](capacity=max(stop - start, 1))
    for i in range(start, stop):  # small-loop(a word, a name or a line)
        plain = plain and data[i] < UInt8(128)
        bytes.append(data[i])
    if plain:
        return String(from_utf8=bytes)
    try:
        return String(from_utf8=bytes)
    except:
        var text = String()
        for i in range(len(bytes)):  # small-loop(the same bytes)
            text += chr(Int(bytes[i]))
        return text^


def io_words_of(data: List[UInt8], start: Int, stop: Int) raises -> List[String]:
    """The words of data[start:stop], cut at blanks: a header's line."""
    var words = List[String]()
    var i = start
    while i < stop:  # small-loop(one line's bytes)
        while i < stop and io_blank(data[i]):  # small-loop(the blanks)
            i += 1
        var first = i
        while i < stop and not io_blank(data[i]):  # small-loop(a word)
            i += 1
        if i > first:
            words.append(io_text(data, first, i))
    return words^


def io_cuts(data: List[UInt8], start: Int, stop: Int) -> List[Int]:
    """The parts of data[start:stop], each from a line's start and of at least IO_PART bytes but the last."""
    var cuts: List[Int] = [start]
    while cuts[len(cuts) - 1] < stop:  # driver-loop: over the parts
        var last = cuts[len(cuts) - 1]
        cuts.append(stop if stop - last <= IO_PART else min(io_line_end(data, last + IO_PART, stop) + 1, stop))
    return cuts^


def io_whole_text(text: String, what: String) raises -> Int:
    """A whole number of a header."""
    var parsed = schema_parse_int(text)
    if not parsed.ok or parsed.overflow:
        raise Error("ValueError: mojolearn.io: " + what + " is '" + text + "', not a whole number")
    return Int(parsed.integer)


def io_whole(data: List[UInt8], start: Int, stop: Int) raises -> Int:
    """int(data[start:stop]), a sign before it or not."""
    var i = start
    var minus = False
    if i < stop and (data[i] == UInt8(45) or data[i] == UInt8(43)):
        minus = data[i] == UInt8(45)
        i += 1
    var x = 0
    var first = i
    while i < stop and i - first < 18 and data[i] >= UInt8(48) and data[i] <= UInt8(57):  # small-loop(a number's digits)
        x = 10 * x + Int(data[i]) - 48
        i += 1
    if i == stop and stop > first:
        return -x if minus else x
    return io_whole_text(io_text(data, start, stop), "a number")


def io_number_text(x: Float64) -> String:
    """The shortest digits that read back as x, a whole number without a point."""
    if x > -1.0e15 and x < 1.0e15:
        var whole = Int(x)
        if Float64(whole) == x and (whole != 0 or bitcast[DType.uint64](x) == UInt64(0)):
            return String(whole)
    return schema_float_repr(x)


def io_number_e(x: Float64, digits: Int) -> String:
    """x in the exponent form with `digits` significant digits: '%.<digits - 1>e' % x."""
    return schema_float_e(x, max(digits, 1) - 1)


def io_padded(text: String, width: Int, left: Bool = False) -> String:
    """`text` in a field of `width`, on its right (or its left)."""
    var blanks = String()
    for _ in range(width - text.byte_length()):  # small-loop(a field's blanks)
        blanks += " "
    return text + blanks if left else blanks + text


def io_joined(texts: List[String]) -> List[UInt8]:
    """The texts one after another."""
    var total = 0
    for k in range(len(texts)):  # small-loop(one text a part of the file)
        total += texts[k].byte_length()
    var data = List[UInt8](capacity=max(total, 1))
    for k in range(len(texts)):  # driver-loop: over the parts, in order
        data.extend(texts[k].as_bytes())
    return data^


def io_texts_given(x: FnArray) raises -> List[String]:
    """The caller's texts: one, or a line of them, each ended by a NUL."""
    var values = List[String]()
    var at = 0
    for _ in range(1 if x.rank() == 0 else x.dims[0]):  # small-loop(the texts)
        var end = at
        while fn_lent[DType.uint8](x.address, end + 1)[end] != UInt8(0):  # small-loop(a text's bytes)
            end += 1
        var bytes = List[UInt8](capacity=end - at + 1)
        bytes.extend(fn_lent[DType.uint8](x.address, end + 1)[at : end])
        values.append(String(from_utf8=bytes))
        at = end + 1
    return values^


# ---------------------------------------------------------------- the order of an array's elements


def io_places(shape: List[Int], to_rows: Bool) -> List[Int]:
    """What one step along each axis is, in elements: of column-major order, or of row-major order."""
    var steps = List[Int](length=len(shape), fill=1)
    if to_rows:
        for k in range(len(shape) - 2, -1, -1):  # small-loop(the axes)
            steps[k] = steps[k + 1] * shape[k + 1]
    else:
        for k in range(1, len(shape)):  # small-loop(the axes)
            steps[k] = steps[k - 1] * shape[k - 1]
    return steps^


def io_reordered(source: Span[UInt8, _], shape: List[Int], item: Int, from_columns: Bool) -> List[UInt8]:
    """The elements, `item` bytes each, of an array in column-major order put in row-major order, or the other way about."""
    var count = 1
    for k in range(len(shape)):  # small-loop(the axes)
        count *= shape[k]
    var got = List[UInt8](length=max(count * item, 8), fill=UInt8(0))
    var steps = io_places(shape, not from_columns)
    var axes = len(shape)

    def one(i: Int) {mut got, imm source, imm shape, imm steps, imm axes, imm item, imm from_columns}:
        # element i of the answer: its place on every axis, then where the source has it
        var rest = i
        var at = 0
        if from_columns:
            for k in range(axes - 1, -1, -1):  # small-loop(the axes, the last the fastest)
                at += (rest % shape[k]) * steps[k]
                rest //= shape[k]
        else:
            for k in range(axes):  # small-loop(the axes, the first the fastest)
                at += (rest % shape[k]) * steps[k]
                rest //= shape[k]
        for b in range(item):  # small-loop(an element's bytes)
            got[i * item + b] = source[at * item + b]

    host_items(one, count, count * (4 * axes + item))
    return got^
