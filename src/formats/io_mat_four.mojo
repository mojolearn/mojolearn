# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
""".mat FILES OF VERSION 4 (loadmat and whosmat; savemat with format='4'), by MathWorks' public description of the level 4 format.

THE FILE is one matrix after another: five int32 words, the name with a NUL behind it, the real parts column after column, then the
imaginary ones. The words are 1000 M + 10 P + T, the rows, the columns, whether there are imaginary parts, and the name's bytes with
its NUL. M is the order of bytes (0 the least first, 1 the greatest); P the numbers' type: 0 float64, 1 float32, 2 int32, 3 int16,
4 uint16, 5 uint8; T is 0 for numbers, 1 for characters (their codes), 2 for a sparse matrix, whose columns are row numbers and column
numbers from 1, the values and, of a complex one, the imaginary parts, and whose last row is (rows, columns, 0). The file has no header:
one of its first four bytes is 0, where a header has text.

THE ANSWER is that of formats/io_mat_read.mojo, without the names a header gives. WRITTEN as SciPy writes: numbers of a type the
format has not become float64; cells, structs and arrays of more than two axes have no form in it.

The numbers are read and put in order across the host's cores. No state."""
from std.memory import bitcast
from core.fn_entry_kit import (
    FN_C128, FN_C64, FN_F32, FN_F64, FN_I32, FN_I64, FN_TEXT, FN_U32, FN_U8, FnArray, fn_item_bytes, fn_lent,
)
from core.host_column import host_items
from core.member_dtypes import MEMBER_I16, MEMBER_I8, MEMBER_U16, MEMBER_U64
from core.result_array import result_shaped
from core.result_keys import answer_text_key
from formats.formats_io import mi_append_u32, mi_i32
from formats.io_mat_read import MatAsk, _real_at, mat_pairs, mat_points, mat_shape_asked, mat_stored_bytes, mat_texts_put
from formats.io_mat_words import (
    MI_DOUBLE, MI_INT16, MI_INT32, MI_INT64, MI_INT8, MI_SINGLE, MI_UINT16, MI_UINT32, MI_UINT64, MI_UINT8, mi_dtype,
)
from formats.io_mat_write import (
    MatItem, mat_double_bytes, mat_extents, mat_groups, mat_is_sparse, mat_sparse_given, mat_sparse_is_complex,
)
from formats.io_words import IoAnswer, io_reordered, io_texts_given
from formats.sparse_make_run import Entries
from formats.text_parts import io_text

comptime _I32_MOST = 2147483647
comptime _FULL = 0
comptime _TEXT = 1
comptime _SPARSE = 2


def _refused(text: String) -> Error:
    return Error("MatReadError: mojolearn.io.loadmat: " + text)


def _not_written(text: String) -> Error:
    return Error("MatWriteError: mojolearn.io.savemat: " + text)


def mat_is_four(data: List[UInt8]) -> Bool:
    """Whether the file has no header: one of its first four bytes is 0."""
    return len(data) >= 4 and (data[0] == UInt8(0) or data[1] == UInt8(0) or data[2] == UInt8(0) or data[3] == UInt8(0))


# ---------------------------------------------------------------- reading


struct _Four(Movable):
    """One matrix of the file: what its words say, and where its numbers and the next matrix stand."""
    var big: Bool
    var kind: Int  #: the numbers' type, a data type of version 5 (MI_*)
    var form: Int  #: _FULL, _TEXT or _SPARSE
    var rows: Int
    var cols: Int
    var complex: Bool
    var name: String
    var at: Int
    var next: Int

    def __init__(out self, data: List[UInt8], at: Int) raises:
        if at + 20 > len(data):
            raise _refused("the file ends inside a matrix's words")
        var word = mi_i32(data, at, False)
        self.big = word < 0 or word > 5000
        if self.big:
            word = mi_i32(data, at, True)
        var order = word // 1000
        var other = word // 100 % 10
        var precision = word // 10 % 10
        self.form = word % 10
        if word < 0 or order != (1 if self.big else 0) or other != 0 or precision > 5 or self.form > _SPARSE:
            raise _refused("a matrix of version 4 begins with the word " + String(word) + ", which is no type of it that is read")
        var kinds: List[Int] = [MI_DOUBLE, MI_SINGLE, MI_INT32, MI_INT16, MI_UINT16, MI_UINT8]
        self.kind = kinds[precision]
        self.rows = mi_i32(data, at + 4, self.big)
        self.cols = mi_i32(data, at + 8, self.big)
        self.complex = mi_i32(data, at + 12, self.big) != 0
        var bytes = mi_i32(data, at + 16, self.big)
        self.name = String()
        self.at = at + 20
        self.next = self.at
        if self.rows < 0 or self.cols < 0 or bytes < 1 or bytes > len(data) - self.at:
            raise _refused("the words of a matrix of version 4 are not a matrix's")
        var stop = self.at
        while stop < self.at + bytes and data[stop] != UInt8(0):  # small-loop(a name's characters)
            stop += 1
        self.name = io_text(data, self.at, stop)
        self.at += bytes
        if self.cols > 0 and self.rows > len(data) // self.cols:  # (a number has a byte at least; the product below stays small)
            raise _refused("the file ends inside the matrix '" + self.name + "'")
        var whole = self.rows * self.cols * self.item() * (2 if self.complex and self.form != _SPARSE else 1)
        if whole > len(data) - self.at:
            raise _refused("the file ends inside the matrix '" + self.name + "'")
        self.next = self.at + whole

    def item(self) -> Int:
        """A number's bytes."""
        return fn_item_bytes(mi_dtype(self.kind))


def _doubles(data: List[UInt8], kind: Int, at: Int, count: Int, big: Bool) -> List[UInt64]:
    """Numbers as float64 words."""
    var words = List[UInt64](length=max(count, 1), fill=UInt64(0))

    def one(i: Int) {mut words, imm data, imm kind, imm at, imm big}:
        words[i] = bitcast[DType.uint64](_real_at(data, kind, at, i, big))

    host_items(one, count, 2 * count)
    return words^


def _four_into(mut answer: IoAnswer, path: String, data: List[UInt8], m: _Four, ask: MatAsk) raises:
    """One matrix as the field, or the fields, under `path`."""
    if m.form == _SPARSE:
        _four_sparse(answer, path, data, m)
        return
    var count = m.rows * m.cols
    var dims: List[Int] = [m.rows, m.cols]
    if m.form == _TEXT:
        var units = List[Int](capacity=max(count, 1))
        for k in range(count):  # small-loop(the characters)
            units.append(Int(_real_at(data, m.kind, m.at, k, m.big)))
        mat_texts_put(answer, path, m.name, dims, mat_points(units, False), ask.squeeze)
        return
    var shape = mat_shape_asked(dims, ask.squeeze)
    var dtype = FN_F64 if ask.by_class else mi_dtype(m.kind)
    if m.complex:
        var single = m.kind == MI_SINGLE and not ask.by_class
        var item = 4 if single else 8
        var im = m.at + count * m.item()
        var a: List[UInt8]
        var b: List[UInt8]
        if single:
            a = mat_stored_bytes(data, m.at, count, 4, m.big)
            b = mat_stored_bytes(data, im, count, 4, m.big)
        else:
            a = mat_double_bytes(_doubles(data, m.kind, m.at, count, m.big))
            b = mat_double_bytes(_doubles(data, m.kind, im, count, m.big))
        var pairs = mat_pairs(a, b, count, item)
        answer.put(result_shaped(path.copy(), FN_C64 if single else FN_C128, shape, io_reordered(Span(pairs), dims, 2 * item, True)))
        return
    var bytes: List[UInt8]
    if dtype == mi_dtype(m.kind):
        bytes = mat_stored_bytes(data, m.at, count, m.item(), m.big)
    else:
        bytes = mat_double_bytes(_doubles(data, m.kind, m.at, count, m.big))
    answer.put(result_shaped(path.copy(), dtype, shape, io_reordered(Span(bytes), dims, fn_item_bytes(dtype), True)))


def _four_sparse(mut answer: IoAnswer, path: String, data: List[UInt8], m: _Four) raises:
    """A sparse matrix as its CSR parts."""
    if m.rows < 1 or (m.cols != 3 and m.cols != 4):
        raise _refused("the sparse matrix '" + m.name + "' is a table of " + String(m.rows) + " rows and " + String(m.cols) + " columns")
    var table = _doubles(data, m.kind, m.at, m.rows * m.cols, m.big)
    var n = m.rows - 1
    var rows = _place(table[n], _I32_MOST, m.name)
    var cols = _place(table[m.rows + n], _I32_MOST, m.name)
    var entries = Entries(rows, cols, True)
    var imaginary = List[UInt64]()
    for k in range(n):  # native data loop (the entries, one pass)
        entries.row.append(Int32(_place(table[k], rows, m.name) - 1))
        entries.col.append(Int32(_place(table[m.rows + k], cols, m.name) - 1))
        entries.value.append(table[2 * m.rows + k])
        if m.cols == 4:
            imaginary.append(table[3 * m.rows + k])
    if m.cols == 4:
        answer.complex_matrix(path, entries, imaginary^)
    else:
        answer.matrix(path, entries)


def _place(word: UInt64, most: Int, name: String) raises -> Int:
    """A row's or a column's number, 1 to `most`; an extent may be 0."""
    var x = bitcast[DType.float64](word)
    if not (x >= 0.0 and x <= Float64(most)) or Float64(Int(x)) != x or (x == 0.0 and most != _I32_MOST):
        raise _refused("the sparse matrix '" + name + "' has an entry outside it")
    return Int(x)


def mat_four_read(mut answer: IoAnswer, data: List[UInt8], ask: MatAsk) raises:
    """loadmat of a version 4 file: the mapping `mdict`."""
    var seen = List[String]()
    var at = 0
    while at < len(data):  # driver-loop: over the variables
        var m = _Four(data, at)
        at = m.next
        if not ask.wants(m.name):
            continue
        for j in range(len(seen)):  # small-loop(the variables before it)
            if seen[j] == m.name:
                raise _refused("the variable '" + m.name + "' stands twice in the file")
        seen.append(m.name)
        _four_into(answer, "mdict." + answer_text_key(m.name), data, m, ask)
    if len(seen) == 0:
        answer.nesting.as_empty_mapping("mdict")


def mat_four_listing(mut answer: IoAnswer, data: List[UInt8]) raises:
    """whosmat of a version 4 file: a list of (name, shape, class)."""
    var found = 0
    var at = 0
    while at < len(data):  # driver-loop: over the variables
        var m = _Four(data, at)
        at = m.next
        var dims: List[Int] = [m.rows, m.cols]
        if m.form == _SPARSE and m.rows > 0 and m.cols >= 3:  # (its last row holds the extents)
            var last = _doubles(data, m.kind, m.at, 2 * m.rows, m.big)
            dims = [_place(last[m.rows - 1], _I32_MOST, m.name), _place(last[2 * m.rows - 1], _I32_MOST, m.name)]
        var path = "variables." + String(found)
        answer.text(path + ".0", m.name)
        answer.wholes(path + ".1", dims)
        answer.nesting.as_tuple(path + ".1", 2)
        answer.text(path + ".2", String("sparse") if m.form == _SPARSE else (String("char") if m.form == _TEXT else String("double")))
        answer.nesting.as_tuple(path, 3)
        found += 1
    answer.nesting.as_list("variables", found)


# ---------------------------------------------------------------- writing


def _begin(mut dst: List[UInt8], precision: Int, form: Int, rows: Int, cols: Int, complex: Bool, name: String) raises:
    """A matrix's words and its name."""
    if rows > _I32_MOST or cols > _I32_MOST:
        raise _not_written("an extent of '" + name + "' does not fit the format")
    mi_append_u32(dst, 10 * precision + form)
    mi_append_u32(dst, rows)
    mi_append_u32(dst, cols)
    mi_append_u32(dst, 1 if complex else 0)
    mi_append_u32(dst, name.byte_length() + 1)
    dst.extend(name.as_bytes())
    dst.append(UInt8(0))


def _numbers(mut dst: List[UInt8], x: FnArray, name: String, column: Bool) raises:
    """A numeric array, real or complex."""
    var dims = mat_extents(x, column)
    if len(dims) != 2:
        raise _not_written("version 4 files hold matrices alone: '" + name + "' has " + String(len(dims)) + " dimensions")
    var count = x.count()
    var pairs = x.dtype == FN_C64 or x.dtype == FN_C128
    var item = fn_item_bytes(x.dtype)
    var turned = io_reordered(fn_lent[DType.uint8](x.address, count * item), dims, item, False)
    var own: List[Int] = [FN_F64, FN_F32, FN_I32, MEMBER_I16, MEMBER_U16, FN_U8]
    var precision = 1 if x.dtype == FN_C64 else 0
    var held = pairs
    for k in range(6):  # small-loop(the format's types)
        if own[k] == x.dtype:
            precision = k
            held = True
    _begin(dst, precision, _FULL, dims[0], dims[1], pairs, name)
    if not held:  # (a type the format has not: float64)
        var kind = MI_UINT8  # (a logical array's bytes)
        if x.dtype == FN_I64:
            kind = MI_INT64
        elif x.dtype == MEMBER_U64:
            kind = MI_UINT64
        elif x.dtype == FN_U32:
            kind = MI_UINT32
        elif x.dtype == MEMBER_I8:
            kind = MI_INT8
        var bytes = mat_double_bytes(_doubles(turned, kind, 0, count, False))
        dst.extend(Span(bytes)[0 : 8 * count])
        return
    if not pairs:
        dst.extend(Span(turned)[0 : count * item])
        return
    var half = item // 2
    for part in range(2):  # small-loop(the real parts, the imaginary ones)
        var line = List[UInt8](length=max(count * half, 1), fill=UInt8(0))

        def one(i: Int) {mut line, imm turned, imm item, imm half, imm part}:
            for b in range(half):  # small-loop(a number's bytes)
                line[i * half + b] = turned[i * item + part * half + b]

        host_items(one, count, count * half)
        dst.extend(Span(line)[0 : count * half])


def _texts(mut dst: List[UInt8], x: FnArray, name: String) raises:
    """Texts, one a row, each filled with blanks to the longest: a byte a character, as SciPy writes them."""
    if x.rank() > 2:
        raise _not_written("the texts of '" + name + "' are one text or a line of them")
    var texts = io_texts_given(x)
    var points = List[List[Int]]()
    var width = 0
    for k in range(len(texts)):  # small-loop(the texts)
        var line = List[Int]()
        for c in texts[k].codepoints():  # small-loop(a text's characters)
            if Int(c) > 255:
                raise _not_written("version 4 files hold a byte a character: '" + name + "' has one of more; write version 5")
            line.append(Int(c))
        width = max(width, len(line))
        points.append(line^)
    _begin(dst, 5, _TEXT, len(texts), width, False, name)
    for k in range(width):  # small-loop(the columns of characters)
        for r in range(len(texts)):  # small-loop(the texts)
            dst.append(UInt8(points[r][k]) if k < len(points[r]) else UInt8(32))


def _sparse(mut dst: List[UInt8], items: List[MatItem], members: List[Int], name: String) raises:
    """A sparse matrix as its table, a column after another."""
    var made = mat_sparse_given(items, members, 1, name, 0)
    var complex = mat_sparse_is_complex(items, members, 1)
    var n = len(made.indices)
    _begin(dst, 0, _SPARSE, n + 1, 4 if complex else 3, False, name)
    var table = List[UInt64](capacity=4 * (n + 1))
    for k in range(n):  # the row numbers, then the rows
        table.append(bitcast[DType.uint64](Float64(Int(made.indices[k]) + 1)))
    table.append(bitcast[DType.uint64](Float64(made.rows)))
    for j in range(made.cols):  # the column numbers, then the columns
        for _ in range(Int(made.indptr[j]), Int(made.indptr[j + 1])):  # small-loop(a column's entries)
            table.append(bitcast[DType.uint64](Float64(j + 1)))
    table.append(bitcast[DType.uint64](Float64(made.cols)))
    table.extend(Span(made.data))
    table.append(UInt64(0))
    if complex:
        var other = mat_sparse_given(items, members, 1, name, 1)
        table.extend(Span(other.data))
        table.append(UInt64(0))
    var bytes = mat_double_bytes(table)
    dst.extend(Span(bytes))


def mat_four_write(items: List[MatItem], column: Bool) raises -> List[UInt8]:
    """savemat's bytes with format='4': the variables in the order they are first given. (One after another: a file of this version is
    a few matrices, and each one's numbers are laid across the cores.)"""
    var names = List[String]()
    var groups = List[List[Int]]()
    mat_groups(items, names, groups)
    var dst = List[UInt8]()
    for k in range(len(names)):  # driver-loop: over the variables, in order
        ref first = items[groups[k][0]]
        if len(first.path) == 1:
            if len(groups[k]) > 1:
                raise _not_written("'" + names[k] + "' is an array and a container at once, or given twice")
            if (first.x.dtype & 255) == FN_TEXT:
                _texts(dst, first.x, names[k])
            else:
                _numbers(dst, first.x, names[k], column)
        elif mat_is_sparse(items, groups[k], 1):
            _sparse(dst, items, groups[k], names[k])
        else:
            raise Error("TypeError: mojolearn.io.savemat: version 4 files hold no cells and no structs ('" + names[k] + "'); write version 5")
    return dst^
