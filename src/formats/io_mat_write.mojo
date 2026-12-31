# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WRITING .mat FILES, level 5 (scipy.io's savemat), which MATLAB from version 5 on, SciPy and formats/io_mat_read.mojo read.

THE CALLER'S ARRAYS come with their names; a name with dots says where in a container an array stands, by the grammar an answer of the
library has (core/result_array.mojo): `s.x` is the field x of the struct s; `c.0`, `c.1` are the cells of the row c; `A.data`,
`A.indices`, `A.indptr` and `A.shape` are the CSR parts of the sparse matrix A. So what loadmat answers can be written as it came.

A numeric array is written in its own class, a line of numbers as a row or, with oned_as='column', a column; texts as rows of
characters filled with blanks. The header holds no date, so a file's bytes follow from its arrays alone; with do_compression each
variable is a zlib stream. Variables are made side by side over the host's cores. No state."""
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FN_I64, FN_TEXT, FnArray, fn_item_bytes, fn_lent
from core.host_column import host_items
from core.member_dtypes import MEMBER_BOOL
from formats.formats_io import mi_append_u16, mi_append_u32, mi_deflate
from formats.io_mat_words import (
    MAT_HEADER, MAT_HEADER_TEXT, MI_COMPRESSED, MI_DOUBLE, MI_INT32, MI_INT8, MI_MATRIX, MI_SINGLE, MI_UINT32, MI_UTF8, MX_CELL,
    MX_CHAR, MX_COMPLEX, MX_DOUBLE, MX_LOGICAL, MX_SINGLE, MX_SPARSE, MX_STRUCT, dtype_class, mx_mi,
)
from formats.io_words import io_reordered, io_texts_given
from formats.sparse_make_run import Entries, Made, SP_CSC, make_from
from formats.sparse_values import words_given

comptime _SIZE_MOST = 0x7FFFFFFF
comptime _I32_MOST = 2147483647
comptime _DEEPEST = 64


def _refused(text: String) -> Error:
    return Error("MatWriteError: mojolearn.io.savemat: " + text)


struct MatItem(Copyable, Movable):
    """One array of the caller's: its name cut at the dots."""
    var path: List[String]
    var x: FnArray

    def __init__(out self, name: String, var x: FnArray):
        self.path = List[String]()
        for part in name.split("."):  # small-loop(a name's parts)
            self.path.append(String(part))
        self.x = x^


struct MatLaid(Copyable, Movable):
    """How the caller wants the file."""
    var column: Bool  #: oned_as='column'
    var names_most: Int  #: the characters of a field's name
    var packed: Bool  #: do_compression

    def __init__(out self, column: Bool, names_most: Int, packed: Bool):
        self.column = column
        self.names_most = names_most
        self.packed = packed


# ---------------------------------------------------------------- elements


def _element(mut dst: List[UInt8], kind: Int, bytes: Span[UInt8, _]) raises:
    """An element with its tag and its padding: the small form of at most four bytes."""
    var n = len(bytes)
    if n > _SIZE_MOST:
        raise _refused("an array of " + String(n) + " bytes does not fit the format's 2 GiB")
    var room = 4
    if n <= 4:
        mi_append_u32(dst, (n << 16) | kind)
    else:
        mi_append_u32(dst, kind)
        mi_append_u32(dst, n)
        room = (n + 7) // 8 * 8
    dst.extend(bytes)
    for _ in range(room - n):  # small-loop(the padding: at most 7 bytes)
        dst.append(UInt8(0))


def _wholes(mut dst: List[UInt8], values: List[Int]) raises:
    """An element of a few int32 numbers."""
    var bytes = List[UInt8]()
    for k in range(len(values)):  # small-loop(the extents, or one width)
        mi_append_u32(bytes, values[k])
    _element(dst, MI_INT32, Span(bytes))


def _begun(array_class: Int, flags: Int, entries: Int, dims: List[Int], name: String) raises -> List[UInt8]:
    """What every matrix begins with: its flags, extents and name."""
    var dst = List[UInt8]()
    var word = List[UInt8]()
    mi_append_u32(word, (flags << 8) | array_class)
    mi_append_u32(word, entries)
    _element(dst, MI_UINT32, Span(word))
    for k in range(len(dims)):  # small-loop(the axes)
        if dims[k] > _I32_MOST:
            raise _refused("an extent of " + String(dims[k]) + " does not fit the format")
    _wholes(dst, dims)
    _element(dst, MI_INT8, name.as_bytes())
    return dst^


def _closed(body: List[UInt8]) raises -> List[UInt8]:
    """The matrix element of its parts."""
    if len(body) > _SIZE_MOST:
        raise _refused("a variable of " + String(len(body)) + " bytes does not fit the format's 2 GiB")
    var dst = List[UInt8](capacity=len(body) + 8)
    mi_append_u32(dst, MI_MATRIX)
    mi_append_u32(dst, len(body))
    dst.extend(Span(body))
    return dst^


def mat_extents(x: FnArray, column: Bool) -> List[Int]:
    """The array's extents in the file, two or more."""
    if x.rank() == 0:
        return [1, 1]
    if x.rank() == 1 and column:
        return [x.dims[0], 1]
    if x.rank() == 1:
        return [1, x.dims[0]]
    return x.dims.copy()


def _numbers(x: FnArray, name: String, column: Bool) raises -> List[UInt8]:
    """A numeric array."""
    var dims = mat_extents(x, column)
    var count = x.count()
    var pairs = x.dtype == FN_C64 or x.dtype == FN_C128
    var array_class = (MX_SINGLE if x.dtype == FN_C64 else MX_DOUBLE) if pairs else dtype_class(x.dtype)
    if array_class == 0:
        raise Error("TypeError: mojolearn.io.savemat: the array '" + name + "' has dtype code " + String(x.dtype) + ", which has no class in a .mat file")
    var item = fn_item_bytes(x.dtype)
    var turned = io_reordered(fn_lent[DType.uint8](x.address, count * item), dims, item, False)
    var flags = MX_COMPLEX if pairs else (MX_LOGICAL if x.dtype == MEMBER_BOOL else 0)
    var dst = _begun(array_class, flags, 0, dims, name)
    if not pairs:
        _element(dst, mx_mi(array_class), Span(turned)[0 : count * item])
        return _closed(dst)
    var half = item // 2
    for part in range(2):  # small-loop(the real parts, the imaginary ones)
        var line = List[UInt8](length=max(count * half, 1), fill=UInt8(0))

        def one(i: Int) {mut line, imm turned, imm item, imm half, imm part}:
            for b in range(half):  # small-loop(a number's bytes)
                line[i * half + b] = turned[i * item + part * half + b]

        host_items(one, count, count * half)
        _element(dst, MI_SINGLE if x.dtype == FN_C64 else MI_DOUBLE, Span(line)[0 : count * half])
    return _closed(dst)


def _texts(x: FnArray, name: String) raises -> List[UInt8]:
    """Texts, one a row, each filled with blanks to the longest."""
    if x.rank() > 2:
        raise _refused("the texts of '" + name + "' are one text or a line of them")
    var texts = io_texts_given(x)
    var rows = len(texts)
    var points = List[List[Int]]()
    var width = 0
    for k in range(rows):  # small-loop(the texts)
        var line = List[Int]()
        for c in texts[k].codepoints():  # small-loop(a text's characters)
            line.append(Int(c))
        width = max(width, len(line))
        points.append(line^)
    var dst = _begun(MX_CHAR, 0, 0, [rows, width], name)
    var all = String()
    for k in range(width):  # small-loop(the columns of characters)
        for r in range(rows):  # small-loop(the texts)
            all += chr(points[r][k]) if k < len(points[r]) else String(" ")
    _element(dst, MI_UTF8, all.as_bytes())
    return _closed(dst)


def _line_of(x: FnArray, name: String, dtype: Int) raises -> List[UInt64]:
    if x.rank() != 1:
        raise _refused("'" + name + "', a part of a sparse matrix, has " + String(x.rank()) + " dimensions, not 1")
    return words_given(x.address, x.dtype, x.count(), dtype)


def mat_sparse_is_complex(items: List[MatItem], members: List[Int], depth: Int) -> Bool:
    """Whether the numbers of a sparse matrix's four parts are complex."""
    for k in range(4):  # small-loop(the four parts)
        ref item = items[members[k]]
        if _part_of(item.path[depth]) == 0:
            return item.x.dtype == FN_C64 or item.x.dtype == FN_C128
    return False


def _parts_of(x: FnArray, name: String, part: Int) raises -> List[UInt64]:
    """The real parts (0) or the imaginary ones (1) of a line of numbers, as float64 bits."""
    if x.dtype != FN_C64 and x.dtype != FN_C128:
        return _line_of(x, name, FN_F64)
    if x.rank() != 1:
        raise _refused("'" + name + "', a part of a sparse matrix, has " + String(x.rank()) + " dimensions, not 1")
    var pairs = words_given(x.address, FN_F32 if x.dtype == FN_C64 else FN_F64, 2 * x.count(), FN_F64)
    var words = List[UInt64](capacity=max(x.count(), 1))
    for k in range(x.count()):  # native data loop (one pass)
        words.append(pairs[2 * k + part])
    return words^


def mat_sparse_given(items: List[MatItem], members: List[Int], depth: Int, name: String, part: Int) raises -> Made:
    """The sparse matrix of four CSR parts, by columns; its values are double, the one type MATLAB's have: the real parts (`part` 0),
    or the imaginary ones, which stand in the same places."""
    var place = List[Int](length=4, fill=0)
    for k in range(4):  # small-loop(the four parts)
        place[_part_of(items[members[k]].path[depth])] = members[k]
    var data = _parts_of(items[place[0]].x, name + ".data", part)
    var indices = _line_of(items[place[1]].x, name + ".indices", FN_I64)
    var indptr = _line_of(items[place[2]].x, name + ".indptr", FN_I64)
    var shape = _line_of(items[place[3]].x, name + ".shape", FN_I64)
    if len(shape) != 2 or len(indices) != len(data):
        raise _refused("the parts of the sparse matrix '" + name + "' do not go together")
    var rows = Int(shape[0])
    var cols = Int(shape[1])
    if rows < 0 or cols < 0 or rows > _I32_MOST or cols > _I32_MOST or len(indptr) != rows + 1:
        raise _refused("the parts of the sparse matrix '" + name + "' do not fit its shape")
    var entries = Entries(rows, cols, True)
    var before = 0
    for i in range(rows + 1):  # the rows, in order
        var end = Int(indptr[i])
        if end < before or end > len(data) or (i == 0 and end != 0) or (i == rows and end != len(data)):
            raise _refused("the indptr of the sparse matrix '" + name + "' does not run from 0 to its entries")
        for k in range(before, end):  # small-loop(the row before's entries)
            var j = Int(indices[k])
            if j < 0 or j >= cols:
                raise _refused("a column number of the sparse matrix '" + name + "' is outside it")
            entries.row.append(Int32(i - 1))
            entries.col.append(Int32(j))
        before = end
    entries.value = data^
    return make_from(entries, SP_CSC)


def _sparse(items: List[MatItem], members: List[Int], depth: Int, name: String) raises -> List[UInt8]:
    """The matrix element of a sparse matrix."""
    var made = mat_sparse_given(items, members, depth, name, 0)
    var pairs = mat_sparse_is_complex(items, members, depth)
    var rows = made.rows
    var cols = made.cols
    var n = len(made.indices)
    var dst = _begun(MX_SPARSE, MX_COMPLEX if pairs else 0, max(n, 1), [rows, cols], name)
    var line = List[UInt8](capacity=4 * max(n, 1))
    for k in range(n):  # the row numbers' bytes
        mi_append_u32(line, Int(made.indices[k]))
    _element(dst, MI_INT32, Span(line))
    line = List[UInt8](capacity=4 * (cols + 1))
    for k in range(cols + 1):  # the column starts' bytes
        mi_append_u32(line, Int(made.indptr[k]))
    _element(dst, MI_INT32, Span(line))
    line = mat_double_bytes(made.data)
    _element(dst, MI_DOUBLE, Span(line)[0 : 8 * n])
    if pairs:
        var other = mat_sparse_given(items, members, depth, name, 1)
        line = mat_double_bytes(other.data)
        _element(dst, MI_DOUBLE, Span(line)[0 : 8 * n])
    return _closed(dst)


def mat_double_bytes(words: List[UInt64]) -> List[UInt8]:
    """The bytes of float64 words, the least first."""
    var line = List[UInt8](length=max(8 * len(words), 1), fill=UInt8(0))

    def one(k: Int) {mut line, imm words}:
        for b in range(8):  # small-loop(a number's bytes)
            line[8 * k + b] = UInt8((words[k] >> UInt64(8 * b)) & 255)

    host_items(one, len(words), 8 * len(words))
    return line^


# ---------------------------------------------------------------- containers


def _part_of(word: String) -> Int:
    """Which of a sparse matrix's parts `word` names, or -1."""
    if word == "data":
        return 0
    if word == "indices":
        return 1
    if word == "indptr":
        return 2
    return 3 if word == "shape" else -1


def mat_is_sparse(items: List[MatItem], members: List[Int], depth: Int) -> Bool:
    if len(members) != 4:
        return False
    var seen = 0
    for k in range(4):  # small-loop(the four arrays)
        ref path = items[members[k]].path
        var part = _part_of(path[depth]) if len(path) == depth + 1 else -1
        if part < 0:
            return False
        seen |= 1 << part
    return seen == 15


def _cell_number(word: String) -> Int:
    """The cell a name's part counts, or -1."""
    var bytes = word.as_bytes()
    var n = 0
    if len(bytes) == 0 or len(bytes) > 9 or (len(bytes) > 1 and bytes[0] == UInt8(48)):
        return -1
    for k in range(len(bytes)):  # small-loop(at most 9 digits)
        if bytes[k] < UInt8(48) or bytes[k] > UInt8(57):
            return -1
        n = 10 * n + Int(bytes[k]) - 48
    return n


def _named_right(name: String, most: Int) raises:
    """Whether MATLAB takes the name: a letter, then letters, digits and underscores."""
    var bytes = name.as_bytes()
    if len(bytes) > most:
        raise _refused("the name '" + name + "' has more than " + String(most) + " characters")
    for k in range(len(bytes)):  # small-loop(a name's characters)
        var c = bytes[k]
        var letter = (c >= UInt8(65) and c <= UInt8(90)) or (c >= UInt8(97) and c <= UInt8(122))
        if not letter and (k == 0 or not ((c >= UInt8(48) and c <= UInt8(57)) or c == UInt8(95))):
            raise _refused("'" + name + "' is no name of MATLAB's: a letter, then letters, digits and underscores")
    if len(bytes) == 0:
        raise _refused("a name is empty")


def _node(items: List[MatItem], members: List[Int], depth: Int, name: String, laid: MatLaid) raises -> List[UInt8]:
    """The matrix element of the arrays `members`, whose names agree in their first `depth` parts: one array, a sparse matrix, a row of
    cells or a struct, whose parts are made by this function again, at most _DEEPEST deep."""
    ref first = items[members[0]]
    if len(first.path) == depth:
        if len(members) > 1:
            raise _refused("'" + name + "' is an array and a container at once, or given twice")
        if (first.x.dtype & 255) == FN_TEXT:
            return _texts(first.x, name)
        return _numbers(first.x, name, laid.column)
    if depth > _DEEPEST:
        raise _refused("cells and structs are nested more than " + String(_DEEPEST) + " deep")
    if mat_is_sparse(items, members, depth):
        return _sparse(items, members, depth, name)
    var keys = List[String]()
    var groups = List[List[Int]]()
    for k in range(len(members)):  # small-loop(the container's arrays)
        ref path = items[members[k]].path
        if len(path) == depth:
            raise _refused("'" + name + "' is an array and a container at once")
        var at = -1
        for j in range(len(keys)):  # small-loop(the parts found)
            if keys[j] == path[depth]:
                at = j
        if at < 0:
            keys.append(path[depth])
            groups.append(List[Int]())
            at = len(keys) - 1
        groups[at].append(members[k])
    if _cell_number(keys[0]) >= 0:
        var order = List[Int](length=len(keys), fill=-1)
        for k in range(len(keys)):  # small-loop(the cells)
            var n = _cell_number(keys[k])
            if n < 0 or n >= len(keys) or order[n] >= 0:
                raise _refused("the cells of '" + name + "' are not numbered 0 to " + String(len(keys) - 1))
            order[n] = k
        var dst = _begun(MX_CELL, 0, 0, [1, len(keys)], name)
        for k in range(len(order)):  # driver-loop: over the cells
            var one = _node(items, groups[order[k]], depth + 1, "", laid)
            dst.extend(Span(one))
        return _closed(dst)
    var dst = _begun(MX_STRUCT, 0, 0, [1, 1], name)
    var width = laid.names_most + 1
    _wholes(dst, [width])
    var names = List[UInt8](length=width * len(keys), fill=UInt8(0))
    for k in range(len(keys)):  # small-loop(the fields)
        _named_right(keys[k], laid.names_most)
        var bytes = keys[k].as_bytes()
        for b in range(len(bytes)):  # small-loop(a field's name)
            names[k * width + b] = bytes[b]
    _element(dst, MI_INT8, Span(names))
    for k in range(len(keys)):  # driver-loop: over the fields
        var one = _node(items, groups[k], depth + 1, "", laid)
        dst.extend(Span(one))
    return _closed(dst)


def mat_groups(items: List[MatItem], mut names: List[String], mut groups: List[List[Int]]) raises:
    """The file's variables: each first part of the names, in the order they are first given, and the arrays that have it."""
    for k in range(len(items)):  # small-loop(the arrays)
        ref name = items[k].path[0]
        var at = -1
        for j in range(len(names)):  # small-loop(the variables found)
            if names[j] == name:
                at = j
        if at < 0:
            _named_right(name, 63)
            names.append(name)
            groups.append(List[Int]())
            at = len(names) - 1
        groups[at].append(k)


def mat_write(items: List[MatItem], laid: MatLaid) raises -> List[UInt8]:
    """savemat's bytes: the variables in the order they are first given."""
    var names = List[String]()
    var groups = List[List[Int]]()
    mat_groups(items, names, groups)
    var n = len(names)
    var made = List[List[UInt8]](length=n, fill=List[UInt8]())
    var why = List[String](length=n, fill=String())
    var work = 0
    for k in range(len(items)):  # small-loop(the arrays)
        work += 8 * items[k].x.count()

    def one(k: Int) {mut made, mut why, imm items, imm groups, imm names, imm laid}:
        try:
            var whole = _node(items, groups[k], 1, names[k], laid)
            if not laid.packed:
                made[k] = whole^
                return
            var small = mi_deflate(whole, 15, -1)
            var dst = List[UInt8](capacity=len(small) + 8)
            mi_append_u32(dst, MI_COMPRESSED)
            mi_append_u32(dst, len(small))
            dst.extend(Span(small))
            made[k] = dst^
        except problem:
            why[k] = String(problem)

    host_items(one, n, work)
    var total = MAT_HEADER
    for k in range(n):  # small-loop(the variables)
        if why[k].byte_length() > 0:
            raise Error(why[k])
        total += len(made[k])
    var file = List[UInt8](capacity=total)
    file.extend(String("MATLAB 5.0 MAT-file, written by Mojolearn").as_bytes())
    while len(file) < MAT_HEADER_TEXT:  # small-loop(the header's blanks)
        file.append(UInt8(32))
    for _ in range(8):  # small-loop(no data of objects)
        file.append(UInt8(0))
    mi_append_u16(file, 0x0100)
    file.append(UInt8(73))  # IM: the least byte first
    file.append(UInt8(77))
    for k in range(n):  # driver-loop: over the variables, in order
        file.extend(Span(made[k]))
    return file^
