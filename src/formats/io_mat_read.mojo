# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""READING .mat FILES, level 5 (scipy.io's loadmat and whosmat; MATLAB's versions 5 to 7.2), by MathWorks' public description of the
format.

THE FILE. A header of 128 bytes, whose last four are the version and the order of bytes; then elements: a data type, a count of
bytes and the bytes, padded to eight. An element of four bytes or fewer may stand in the tag itself. A variable is one element
`matrix`, or a `compressed` one, a zlib stream that holds it. A matrix is again elements: its flags and class, its extents, its
name, then the numbers (real, imaginary), a sparse matrix's row numbers, column starts and values, or the matrices of a cell's
cells and of a struct's fields. Numbers are in column-major order, in the smallest type that holds them.

THE ANSWER, by the grammar of core/result_array.mojo: `mdict` maps a name to an array in row-major order; characters are texts, one a
row; a sparse matrix is its CSR parts; a cell array is a list of its rows, each a list; a struct is a mapping, an array of structs a
list of rows of them. An array keeps the type the file stores it in, or its class's with mat_dtype. An object of a class of MATLAB's
older kind, which the format lays out as a struct behind its class's name, is a mapping of `classname` and `fields`.

REFUSED IN WORDS: function handles, objects of a classdef class, whose layout MathWorks does not publish, and characters or cells of more than two axes. Files of version 4
(formats/io_mat_four.mojo) and of version 7.3, which is HDF5 (io_mat_hdf.mojo), have readers of their own that answer in the same form.

Compressed variables are unpacked side by side; the bytes of an array are put in order across the host's cores. No state."""
from std.memory import bitcast
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FN_U8, fn_item_bytes
from core.host_column import host_items
from core.result_array import result_shaped
from core.result_keys import answer_text_key
from formats.formats_io import mi_f32, mi_f64, mi_i16, mi_i32, mi_i64, mi_inflate, mi_u16, mi_u32, mi_u64
from formats.io_mat_words import (
    MAT_HEADER, MAT_HEADER_TEXT, MI_COMPRESSED, MI_DOUBLE, MI_INT16, MI_INT32, MI_INT64, MI_INT8, MI_MATRIX, MI_SINGLE, MI_UINT16,
    MI_UINT32, MI_UINT64, MI_UINT8, MI_UTF16, MI_UTF32, MI_UTF8, MX_CELL, MX_CHAR, MX_COMPLEX, MX_GLOBAL, MX_LOGICAL, MX_OBJECT,
    MX_SPARSE, MX_STRUCT, class_name, mi_dtype, mx_mi,
)
from formats.io_words import IoAnswer, io_reordered
from formats.sparse_make_run import Entries
from formats.text_parts import io_text

comptime _DEEPEST = 64
comptime _I32_MOST = 2147483647


def _refused(text: String) -> Error:
    return Error("MatReadError: mojolearn.io.loadmat: " + text)


struct MatAsk(Copyable, Movable):
    """What the caller asks of the arrays."""
    var by_class: Bool  #: mat_dtype
    var squeeze: Bool  #: squeeze_me
    #: the variables wanted; none: every one
    var names: List[String]
    var named: Bool

    def __init__(out self, by_class: Bool, squeeze: Bool, var names: List[String], named: Bool):
        self.by_class = by_class
        self.squeeze = squeeze
        self.names = names^
        self.named = named

    def wants(self, name: String) -> Bool:
        if not self.named:
            return True
        for k in range(len(self.names)):  # small-loop(the names asked for)
            if self.names[k] == name:
                return True
        return False


struct _Element(ImplicitlyCopyable, Movable):
    """One element: its data type, where its bytes stand, and where the next one begins."""
    var kind: Int
    var at: Int
    var size: Int
    var next: Int
    #: where its tag stands
    var tag: Int

    def __init__(out self, data: List[UInt8], at: Int, stop: Int, big: Bool) raises:
        self.tag = at
        if at + 8 > stop:
            raise _refused("the file ends inside an element's tag")
        var word = mi_u32(data, at, big)
        if (word >> 16) != 0:  # the small form
            self.kind = word & 0xFFFF
            self.size = word >> 16
            self.at = at + 4
            self.next = at + 8
            if self.size > 4:
                raise _refused("a small element holds " + String(self.size) + " bytes")
            return
        self.kind = word
        self.size = mi_u32(data, at + 4, big)
        self.at = at + 8
        if self.at + self.size > stop:
            raise _refused("the file ends inside an element of " + String(self.size) + " bytes")
        self.next = self.at + (self.size if word == MI_COMPRESSED else (self.size + 7) // 8 * 8)

    def count(self) raises -> Int:
        """The numbers it holds."""
        var dtype = mi_dtype(self.kind)
        if dtype < 0:
            raise _refused("an element of data type " + String(self.kind) + " stands where numbers do")
        return self.size // fn_item_bytes(dtype)


def _whole_at(data: List[UInt8], e: _Element, k: Int, big: Bool) raises -> Int:
    """Number k of an element of integers."""
    if e.kind == MI_INT32:
        return mi_i32(data, e.at + 4 * k, big)
    if e.kind == MI_UINT32:
        return mi_u32(data, e.at + 4 * k, big)
    if e.kind == MI_UINT16:
        return mi_u16(data, e.at + 2 * k, big)
    if e.kind == MI_INT16:
        return mi_i16(data, e.at + 2 * k, big)
    if e.kind == MI_UINT8 or e.kind == MI_INT8:
        return Int(data[e.at + k])
    raise _refused("an element of data type " + String(e.kind) + " stands where integers do")


def _real_at(data: List[UInt8], kind: Int, at: Int, k: Int, big: Bool) -> Float64:
    """Number k of an element of numbers as a float64."""
    if kind == MI_DOUBLE:
        return mi_f64(data, at + 8 * k, big)
    if kind == MI_SINGLE:
        return mi_f32(data, at + 4 * k, big)
    if kind == MI_INT8:
        var v = Int(data[at + k])
        return Float64(v - 256 if v >= 128 else v)
    if kind == MI_UINT8:
        return Float64(Int(data[at + k]))
    if kind == MI_INT16:
        return Float64(mi_i16(data, at + 2 * k, big))
    if kind == MI_UINT16:
        return Float64(mi_u16(data, at + 2 * k, big))
    if kind == MI_INT32:
        return Float64(mi_i32(data, at + 4 * k, big))
    if kind == MI_UINT32:
        return Float64(mi_u32(data, at + 4 * k, big))
    if kind == MI_INT64:
        return Float64(mi_i64(data, at + 8 * k, big))
    return Float64(mi_u64(data, at + 8 * k, big))


struct _Matrix(Movable):
    """The parts every matrix begins with, and where the rest stands."""
    var array_class: Int
    var flags: Int
    var dims: List[Int]
    var name: String
    var count: Int
    var at: Int

    def __init__(out self, data: List[UInt8], at: Int, stop: Int, big: Bool) raises:
        var flags = _Element(data, at, stop, big)
        if flags.kind != MI_UINT32 or flags.size < 8:
            raise _refused("a matrix does not begin with its flags")
        var word = mi_u32(data, flags.at, big)
        self.array_class = word & 255
        self.flags = (word >> 8) & 255
        self.dims = List[Int]()
        self.name = String()
        self.count = 1
        self.at = flags.next
        if self.array_class == 17:  # (an opaque object has a layout of its own)
            var own = _Element(data, self.at, stop, big)
            self.name = io_text(data, own.at, own.at + own.size)
            return
        var extents = _Element(data, self.at, stop, big)
        var axes = extents.count()
        if axes < 2 or axes > 8:
            raise _refused("a matrix has " + String(axes) + " axes; 2 to 8 are read")
        for k in range(axes):  # small-loop(the axes)
            var n = _whole_at(data, extents, k, big)
            if n < 0 or (n > 0 and self.count > 140737488355328 // n):
                raise _refused("an extent of " + String(n) + " is no matrix's")
            self.dims.append(n)
            self.count *= n
        var name = _Element(data, extents.next, stop, big)
        self.name = io_text(data, name.at, name.at + name.size)
        self.at = name.next


def mat_shape_asked(dims: List[Int], squeeze: Bool) -> List[Int]:
    """The extents, or with squeeze_me those that are not 1."""
    if not squeeze:
        return dims.copy()
    var kept = List[Int]()
    for k in range(len(dims)):  # small-loop(the axes)
        if dims[k] != 1:
            kept.append(dims[k])
    return kept^


# ---------------------------------------------------------------- numbers


def mat_stored_bytes(data: List[UInt8], at: Int, count: Int, item: Int, big: Bool) -> List[UInt8]:
    """The bytes of the `count` numbers that begin at `at`, the least of each number first."""
    var got = List[UInt8](length=max(count * item, 8), fill=UInt8(0))

    def one(i: Int) {mut got, imm data, imm at, imm item, imm big}:
        for b in range(item):  # small-loop(a number's bytes)
            got[i * item + b] = data[at + i * item + (item - 1 - b if big else b)]

    host_items(one, count, count * item)
    return got^


def _as_class(data: List[UInt8], e: _Element, count: Int, dtype: Int, big: Bool) raises -> List[UInt8]:
    """The element's numbers as numbers of the class's dtype: MATLAB stores a double array of small integers in fewer bytes."""
    var item = fn_item_bytes(dtype)
    var got = List[UInt8](length=max(count * item, 8), fill=UInt8(0))
    var kind = e.kind
    var at = e.at
    var real = dtype == FN_F64
    var single = dtype == FN_F32

    def one(i: Int) {mut got, imm data, imm kind, imm at, imm item, imm real, imm single, imm big}:
        var word: UInt64
        if real:
            word = bitcast[DType.uint64](_real_at(data, kind, at, i, big))
        elif single:
            word = UInt64(bitcast[DType.uint32](Float32(_real_at(data, kind, at, i, big))))
        elif kind == MI_INT64 or kind == MI_UINT64:
            word = mi_u64(data, at + 8 * i, big)
        else:
            word = Int64(Int(_real_at(data, kind, at, i, big))).cast[DType.uint64]()
        for b in range(item):  # small-loop(a number's bytes)
            got[i * item + b] = UInt8((word >> UInt64(8 * b)) & 255)

    host_items(one, count, 4 * count)
    return got^


def mat_pairs(a: List[UInt8], b: List[UInt8], count: Int, item: Int) -> List[UInt8]:
    """The complex numbers of `count` real parts and as many imaginary ones, `item` bytes each."""
    var pairs = List[UInt8](length=max(2 * count * item, 8), fill=UInt8(0))

    def one(i: Int) {mut pairs, imm a, imm b, imm item}:
        for k in range(item):  # small-loop(a number's bytes)
            pairs[2 * i * item + k] = a[i * item + k]
            pairs[(2 * i + 1) * item + k] = b[i * item + k]

    host_items(one, count, 2 * count * item)
    return pairs^


def _numbers(mut answer: IoAnswer, path: String, data: List[UInt8], m: _Matrix, stop: Int, big: Bool, ask: MatAsk) raises:
    """A numeric array, real or complex."""
    var re = _Element(data, m.at, stop, big)
    if re.count() != m.count:
        raise _refused("the array '" + m.name + "' has " + String(re.count()) + " numbers, not the " + String(m.count) + " of its extents")
    var shape = mat_shape_asked(m.dims, ask.squeeze)
    if (m.flags & MX_COMPLEX) != 0:
        var im = _Element(data, re.next, stop, big)
        if im.count() != m.count:
            raise _refused("the array '" + m.name + "' has imaginary parts for " + String(im.count()) + " numbers of " + String(m.count))
        var single = re.kind == MI_SINGLE and im.kind == MI_SINGLE
        var part = FN_F32 if single else FN_F64
        var item = fn_item_bytes(part)
        var pairs = mat_pairs(_as_class(data, re, m.count, part, big), _as_class(data, im, m.count, part, big), m.count, item)
        answer.put(result_shaped(path.copy(), FN_C64 if single else FN_C128, shape, io_reordered(Span(pairs), m.dims, 2 * item, True)))
        return
    var dtype = mi_dtype(re.kind)
    var words: List[UInt8]
    if ask.by_class and (m.flags & MX_LOGICAL) == 0 and mx_mi(m.array_class) != re.kind:
        dtype = mi_dtype(mx_mi(m.array_class))
        words = _as_class(data, re, m.count, dtype, big)
    else:
        words = mat_stored_bytes(data, re.at, m.count, fn_item_bytes(dtype), big)
    answer.put(result_shaped(path.copy(), dtype, shape, io_reordered(Span(words), m.dims, fn_item_bytes(dtype), True)))


# ---------------------------------------------------------------- characters


def _characters(data: List[UInt8], e: _Element, big: Bool) raises -> List[Int]:
    """The element's characters as code points; a surrogate pair is one."""
    var points = List[Int]()
    if e.kind == MI_UTF8:
        var text = io_text(data, e.at, e.at + e.size)
        for c in text.codepoints():  # small-loop(one text's characters)
            points.append(Int(c))
        return points^
    var units = List[Int]()
    var item = 1 if e.kind == MI_INT8 or e.kind == MI_UINT8 else (4 if e.kind == MI_UTF32 or e.kind == MI_UINT32 else 2)
    if e.kind != MI_INT8 and e.kind != MI_UINT8 and e.kind != MI_UTF16 and e.kind != MI_UINT16 and e.kind != MI_UTF32 and e.kind != MI_UINT32:
        raise _refused("characters are stored as the data type " + String(e.kind))
    for k in range(e.size // item):  # small-loop(one text's characters)
        units.append(Int(data[e.at + k]) if item == 1 else (mi_u16(data, e.at + 2 * k, big) if item == 2 else mi_u32(data, e.at + 4 * k, big)))
    return mat_points(units, item == 2)


def mat_points(units: List[Int], paired: Bool) -> List[Int]:
    """The code points of characters; `paired`: of UTF-16 units, of which two may be one character."""
    var points = List[Int]()
    var k = 0
    while k < len(units):  # small-loop(the same characters)
        var c = units[k]
        k += 1
        if paired and c >= 0xD800 and c < 0xDC00 and k < len(units) and units[k] >= 0xDC00 and units[k] < 0xE000:
            c = 0x10000 + ((c - 0xD800) << 10) + units[k] - 0xDC00
            k += 1
        points.append(c if c < 0xD800 or (c >= 0xE000 and c < 0x110000) else 0xFFFD)
    return points^


def _char_rows(mut answer: IoAnswer, path: String, data: List[UInt8], m: _Matrix, stop: Int, big: Bool, squeeze: Bool) raises:
    """A character array: a text a row."""
    var points = List[Int]()
    if m.count > 0:
        points = _characters(data, _Element(data, m.at, stop, big), big)
    mat_texts_put(answer, path, m.name, m.dims, points, squeeze)


def mat_texts_put(mut answer: IoAnswer, path: String, name: String, dims: List[Int], points: List[Int], squeeze: Bool) raises:
    """The characters `points` of the array `name`, column after column, as a text a row."""
    if len(dims) != 2:
        raise Error("NotImplementedError: mojolearn.io.loadmat: the characters of '" + name + "' have " + String(len(dims)) + " axes; rows of characters are read")
    var rows = dims[0]
    var texts = List[String]()
    if rows * dims[1] > 0:
        # (a character of two units in a file that counts units: the row is what there is)
        if len(points) != rows * dims[1] and rows != 1:
            raise _refused("the characters of '" + name + "' do not fill its rows")
        for r in range(rows):  # small-loop(the texts)
            var text = String()
            for k in range(r, len(points), rows):  # small-loop(a text's characters)
                text += chr(points[k])
            texts.append(text^)
    if squeeze and len(texts) == 1:
        answer.text(path, texts[0])
    elif squeeze and len(texts) == 0:
        answer.text(path, "")
    else:
        answer.texts(path, texts)


# ---------------------------------------------------------------- sparse matrices


def _sparse(mut answer: IoAnswer, path: String, data: List[UInt8], m: _Matrix, stop: Int, big: Bool) raises:
    if len(m.dims) != 2 or m.dims[0] > _I32_MOST or m.dims[1] > _I32_MOST:
        raise _refused("the extents of the sparse matrix '" + m.name + "' are no matrix's")
    var ir = _Element(data, m.at, stop, big)
    var jc = _Element(data, ir.next, stop, big)
    var pr = _Element(data, jc.next, stop, big)
    var cols = m.dims[1]
    if jc.count() < cols + 1:
        raise _refused("the sparse matrix '" + m.name + "' has too few column starts")
    var n = _whole_at(data, jc, cols, big)
    if n < 0 or ir.count() < n or pr.count() < n:
        raise _refused("the sparse matrix '" + m.name + "' has fewer entries than its columns state")
    var entries = Entries(m.dims[0], cols, True)
    entries.row = List[Int32](capacity=n)
    entries.col = List[Int32](capacity=n)
    entries.value = List[UInt64](capacity=n)
    var before = 0
    for j in range(cols):  # the columns, in order
        var end = _whole_at(data, jc, j + 1, big)
        if end < before or end > n:
            raise _refused("the column starts of the sparse matrix '" + m.name + "' fall")
        for k in range(before, end):  # small-loop(a column's entries)
            var i = _whole_at(data, ir, k, big)
            if i < 0 or i >= m.dims[0]:
                raise _refused("a row number of the sparse matrix '" + m.name + "' is outside it")
            entries.row.append(Int32(i))
            entries.col.append(Int32(j))
            entries.value.append(bitcast[DType.uint64](_real_at(data, pr.kind, pr.at, k, big)))
        before = end
    if (m.flags & MX_COMPLEX) == 0:
        answer.matrix(path, entries)
        return
    var pi = _Element(data, pr.next, stop, big)
    if pi.count() < n:
        raise _refused("the sparse matrix '" + m.name + "' has fewer imaginary parts than entries")
    var imaginary = List[UInt64](capacity=n)
    for k in range(n):  # the entries, in the order above
        imaginary.append(bitcast[DType.uint64](_real_at(data, pi.kind, pi.at, k, big)))
    answer.complex_matrix(path, entries, imaginary^)


# ---------------------------------------------------------------- one matrix, and those in it


def mat_rows_and_cols(dims: List[Int], name: String, what: String) raises -> Tuple[Int, Int]:
    if len(dims) != 2:
        raise Error("NotImplementedError: mojolearn.io.loadmat: the " + what + " '" + name + "' has " + String(len(dims)) + " axes; rows and columns are read")
    return (dims[0], dims[1])


def mat_item_paths(mut answer: IoAnswer, path: String, rows: Int, cols: Int, flat: Bool) -> List[String]:
    """The path of each cell in column-major order, the file's: path.<row>.<column>, or with `flat` path.<k> of a line of cells."""
    var paths = List[String](capacity=max(rows * cols, 1))
    if flat:
        answer.nesting.as_list(path, rows * cols)
        for k in range(rows * cols):  # small-loop(the cells)
            paths.append(path + "." + String(k))
        return paths^
    answer.nesting.as_list(path, rows)
    for i in range(rows):  # small-loop(the rows)
        answer.nesting.as_list(path + "." + String(i), cols)
    for j in range(cols):  # small-loop(the cells)
        for i in range(rows):  # small-loop(a column's)
            paths.append(path + "." + String(i) + "." + String(j))
    return paths^


def _matrix_into(mut answer: IoAnswer, path: String, data: List[UInt8], at: Int, stop: Int, big: Bool, ask: MatAsk, depth: Int) raises -> Int:
    """The matrix element at `at` as the fields under `path`; where the next element begins. A cell's and a struct's matrices are read
    by this function again, at most _DEEPEST deep."""
    if depth > _DEEPEST:
        raise _refused("cells and structs are nested more than " + String(_DEEPEST) + " deep")
    var e = _Element(data, at, stop, big)
    if e.kind != MI_MATRIX:
        raise _refused("an element of data type " + String(e.kind) + " stands where a matrix does")
    var end = e.at + e.size
    if e.size == 0:  # an empty place: MATLAB's []
        answer.put(result_shaped(path.copy(), FN_F64, [0, 0], List[UInt8](length=8, fill=UInt8(0))))
        return e.next
    var m = _Matrix(data, e.at, end, big)
    if mx_mi(m.array_class) != 0:
        _numbers(answer, path, data, m, end, big, ask)
        return e.next
    if m.array_class == MX_CHAR:
        _char_rows(answer, path, data, m, end, big, ask.squeeze)
        return e.next
    if m.array_class == MX_SPARSE:
        _sparse(answer, path, data, m, end, big)
        return e.next
    if m.array_class != MX_CELL and m.array_class != MX_STRUCT and m.array_class != MX_OBJECT:
        raise Error("NotImplementedError: mojolearn.io.loadmat: the " + class_name(m.array_class, 0) + " '" + m.name + "' is not read; leave it out with variable_names")
    var size = mat_rows_and_cols(m.dims, m.name, "cell array" if m.array_class == MX_CELL else "struct array")
    var count = size[0] * size[1]
    if count > e.size:  # (a cell takes at least a tag)
        raise _refused("'" + m.name + "' has more cells than bytes")
    var next = m.at
    if m.array_class == MX_CELL:
        var paths = mat_item_paths(answer, path, size[0], size[1], ask.squeeze and (size[0] == 1 or size[1] == 1))
        for k in range(count):  # driver-loop: over the cells
            next = _matrix_into(answer, paths[k], data, next, end, big, ask, depth + 1)
        return e.next
    var inside = path.copy()
    if m.array_class == MX_OBJECT:  # (its class's name, then a struct)
        var own = _Element(data, next, end, big)
        answer.text(path + ".classname", io_text(data, own.at, own.at + own.size))
        inside = path + ".fields"
        next = own.next
    var width_of = _Element(data, next, end, big)
    var width = _whole_at(data, width_of, 0, big)
    var names = _Element(data, width_of.next, end, big)
    if width < 1:
        raise _refused("the field names of '" + m.name + "' have no width")
    next = names.next
    var keys = List[String]()
    for k in range(names.size // width):  # small-loop(the fields)
        var first = names.at + k * width
        var last = first
        while last < first + width and data[last] != UInt8(0):  # small-loop(a name's characters)
            last += 1
        keys.append(answer_text_key(io_text(data, first, last)))
    var paths: List[String] = [inside.copy()]
    if count != 1:
        paths = mat_item_paths(answer, inside, size[0], size[1], ask.squeeze and (size[0] == 1 or size[1] == 1))
    for k in range(count):  # driver-loop: over the structs
        if len(keys) == 0:
            answer.nesting.as_empty_mapping(paths[k])
        for f in range(len(keys)):  # driver-loop: over the fields
            next = _matrix_into(answer, paths[k] + "." + keys[f], data, next, end, big, ask, depth + 1)
    return e.next


# ---------------------------------------------------------------- the file


struct _File(Movable):
    """The variables of a file, each as bytes that hold its matrix element: the file's own, or those unpacked from it."""
    var data: List[UInt8]
    var big: Bool
    var elements: List[_Element]
    var unpacked: List[List[UInt8]]

    def __init__(out self, var data: List[UInt8]) raises:
        self.big = False
        self.elements = List[_Element]()
        self.unpacked = List[List[UInt8]]()
        var stop = len(data)
        if stop < MAT_HEADER:
            raise _refused("the file has " + String(stop) + " bytes, fewer than a header")
        if data[126] == UInt8(77) and data[127] == UInt8(73):  # MI
            self.big = True
        elif data[126] != UInt8(73) or data[127] != UInt8(77):
            raise _refused("Unknown mat file type: the header has no order of bytes")
        var version = mi_u16(data, 124, self.big) >> 8
        if version != 1:  # (2 is version 7.3's, formats/io_mat_hdf.mojo; a file of version 4, io_mat_four.mojo, has no header)
            raise _refused("Unknown mat file type, version " + String(version))
        var at = MAT_HEADER
        while at + 8 <= stop:  # small-loop(the variables)
            var e = _Element(data, at, stop, self.big)
            self.elements.append(e)
            at = e.next
        self.unpacked = _unpacked(data, self.elements)
        self.data = data^


def _unpacked(data: List[UInt8], elements: List[_Element]) raises -> List[List[UInt8]]:
    """Every compressed variable's bytes, side by side over the host's cores; none for the others."""
    var n = len(elements)
    var held = List[List[UInt8]](length=n, fill=List[UInt8]())
    var why = List[String](length=n, fill=String())
    var packed = 0
    for k in range(n):  # small-loop(the variables)
        packed += elements[k].size if elements[k].kind == MI_COMPRESSED else 0
    if packed == 0:
        return held^

    def one(k: Int) {mut held, mut why, imm elements, imm data}:
        if elements[k].kind != MI_COMPRESSED:
            return
        var own = List[UInt8](capacity=elements[k].size)
        own.extend(Span(data)[elements[k].at : elements[k].at + elements[k].size])
        try:
            held[k] = mi_inflate(own, 0, 15, "a variable of the .mat file")
        except problem:
            why[k] = String(problem)

    host_items(one, n, 32 * packed)
    for k in range(n):  # small-loop(the variables)
        if why[k].byte_length() > 0:
            raise Error(why[k])
    return held^


def _head_of(data: List[UInt8], at: Int, stop: Int, big: Bool) raises -> _Matrix:
    var e = _Element(data, at, stop, big)
    if e.kind != MI_MATRIX:
        raise _refused("a variable is an element of data type " + String(e.kind) + ", not a matrix")
    return _Matrix(data, e.at, e.at + e.size, big)


def mat_header_put(mut answer: IoAnswer, data: List[UInt8], version: String) raises:
    """What the first 116 bytes of a file say, and its version."""
    var end = MAT_HEADER_TEXT
    while end > 0 and (data[end - 1] == UInt8(32) or data[end - 1] == UInt8(0)):  # small-loop(the header's padding)
        end -= 1
    answer.text("mdict.__header__", io_text(data, 0, end))
    answer.text("mdict.__version__", version)


def mat_read(mut answer: IoAnswer, var data: List[UInt8], ask: MatAsk) raises:
    """loadmat: the mapping `mdict`."""
    var file = _File(data^)
    mat_header_put(answer, file.data, "1.0")
    var globals = List[String]()
    var seen = List[String]()
    for k in range(len(file.elements)):  # driver-loop: over the variables
        if file.elements[k].kind == MI_COMPRESSED:
            _variable(answer, file.unpacked[k], 0, file.big, ask, globals, seen)
        else:
            _variable(answer, file.data, file.elements[k].tag, file.big, ask, globals, seen)
    answer.texts("mdict.__globals__", globals)


def _variable(mut answer: IoAnswer, data: List[UInt8], at: Int, big: Bool, ask: MatAsk, mut globals: List[String],
              mut seen: List[String]) raises:
    """One variable of the file, if the caller wants it."""
    var m = _head_of(data, at, len(data), big)
    if m.name.byte_length() == 0 or not ask.wants(m.name):  # (a file's own data on objects has no name)
        return
    if (m.flags & MX_GLOBAL) != 0:
        globals.append(m.name)
    for j in range(len(seen)):  # small-loop(the variables before it)
        if seen[j] == m.name:
            raise _refused("the variable '" + m.name + "' stands twice in the file")
    seen.append(m.name)
    _ = _matrix_into(answer, "mdict." + answer_text_key(m.name), data, at, len(data), big, ask, 0)


def _listed(mut answer: IoAnswer, data: List[UInt8], at: Int, big: Bool, found: Int) raises -> Int:
    """One variable's row of the listing; the rows so far."""
    var m = _head_of(data, at, len(data), big)
    if m.name.byte_length() == 0:
        return found
    var path = "variables." + String(found)
    answer.text(path + ".0", m.name)
    answer.wholes(path + ".1", m.dims)
    answer.nesting.as_tuple(path + ".1", len(m.dims))
    answer.text(path + ".2", class_name(m.array_class, m.flags))
    answer.nesting.as_tuple(path, 3)
    return found + 1


def mat_listing(mut answer: IoAnswer, var data: List[UInt8]) raises:
    """whosmat: a list of (name, shape, class)."""
    var file = _File(data^)
    var found = 0
    for k in range(len(file.elements)):  # driver-loop: over the variables
        if file.elements[k].kind == MI_COMPRESSED:
            found = _listed(answer, file.unpacked[k], 0, file.big, found)
        else:
            found = _listed(answer, file.data, file.elements[k].tag, file.big, found)
    answer.nesting.as_list("variables", found)


def _apart(mut answer: IoAnswer, file: _File, k: Int, data: List[UInt8], at: Int, found: Int) raises -> Int:
    """Variable k, whose matrix is at data[at], as a file of its own; the files so far."""
    var m = _head_of(data, at, len(data), file.big)
    if m.name.byte_length() == 0:  # (a file's own data on objects)
        return found
    var first = file.elements[k].tag
    var stop = min(file.elements[k].next, len(file.data))
    var own = List[UInt8](capacity=MAT_HEADER + stop - first)
    own.extend(Span(file.data)[0 : MAT_HEADER])
    own.extend(Span(file.data)[first : stop])
    var size = len(own)
    var path = "named_mats." + String(found)
    answer.text(path + ".0", m.name)
    answer.put(result_shaped(path + ".1", FN_U8, [size], own^))
    answer.nesting.as_tuple(path, 2)
    return found + 1


def mat_apart(mut answer: IoAnswer, var data: List[UInt8]) raises:
    """varmats_from_mat: a list of (name, the bytes of a file of that variable alone), each variable as it stands, packed or not."""
    var file = _File(data^)
    var found = 0
    for k in range(len(file.elements)):  # driver-loop: over the variables
        if file.elements[k].kind == MI_COMPRESSED:
            found = _apart(answer, file, k, file.unpacked[k], 0, found)
        else:
            found = _apart(answer, file, k, file.data, file.elements[k].tag, found)
    answer.nesting.as_list("named_mats", found)


def mat_version(mut answer: IoAnswer, data: List[UInt8], four: Bool) raises:
    """matfile_version: 0 and 0 for a file of version 4 (`four`), which has no header; else the header's two bytes."""
    var major = 0
    var minor = 0
    if not four:
        if len(data) < MAT_HEADER:
            raise _refused("the file has " + String(len(data)) + " bytes, fewer than a header")
        var big = data[126] == UInt8(77) and data[127] == UInt8(73)  # MI
        if not big and (data[126] != UInt8(73) or data[127] != UInt8(77)):
            raise _refused("Unknown mat file type: the header has no order of bytes")
        var version = mi_u16(data, 124, big)
        major = version >> 8
        minor = version & 255
        if major != 1 and major != 2:
            raise _refused("Unknown mat file type, version " + String(major) + ", " + String(minor))
    answer.whole("major_version", major)
    answer.whole("minor_version", minor)
