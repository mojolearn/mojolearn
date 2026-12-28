# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE MATRIX IN A .npz FILE, as scipy.sparse.save_npz and load_npz lay it out (lane w1000, 2026-12-28).

THE FILE is a ZIP archive of .npy members, in this order (scipy/sparse/_matrix_io.py and numpy's savez, read for behaviour):
  csr, csc, bsr  indices, indptr, format, shape, data, _is_array
  dia            offsets, format, shape, data, _is_array
  coo            row, col, format, shape, data, _is_array
`format` is the format's name as one bytes value ('|S3'), `shape` two int64 numbers, `_is_array` one True: the file holds a
sparse array, so SciPy reads it as csr_array and so on. The bytes are numpy's own: a version 1.0 header padded to 64 bytes
with room for the first axis to grow, and Python's zipfile records with the ZIP64 field numpy always asks for, dated 1980.
An uncompressed file is the reference's byte for byte; in a compressed one the members are deflated by the system's zlib at
its default level, as Python's are. A dia or bsr matrix is written from its own arrays (`npz_save` takes any `Made`).

ONE MECHANISM: the ZIP directory, the CRC and the .npy parser are the core's (core/native_archive_*.mojo: a truncated or
foreign file is refused there and here, in words), zlib and the file calls are formats/formats_io.mojo's. The members are
encoded side by side. A file is host bytes on every column. Once per call; no state."""
from std.builtin.sort import sort
from core.archive_member_common import ARCHIVE_C_PYTHON_MICRO, ARCHIVE_C_PYTHON_MINOR, archive_codec_classed
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, fn_lent
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.native_archive_fields import native_archive_field_index
from core.native_archive_npy_header import npy_shape_text
from core.native_archive_read import NativeArchiveDecoded, native_archive_read
from core.native_archive_span import ArchiveSpan
from core.native_archive_write import archive_crc32, archive_footer, archive_text_bytes, archive_uint, archive_zlib
from formats.formats_io import mi_deflate, mi_file_bytes, mi_write_file
from formats.sparse_make_run import Made, SP_BSR, SP_COO, SP_CSC, SP_CSR, SP_DIA
from formats.sparse_values import values_dtype_is_real, word_of_f32, word_of_f64

comptime _GROWTH_DIGITS = 21  # the digits numpy keeps free for the first axis
comptime _ZIP32_MOST = 2147483647


def format_name(format: Int) -> String:
    if format == SP_CSR:
        return "csr"
    if format == SP_CSC:
        return "csc"
    if format == SP_COO:
        return "coo"
    return "dia" if format == SP_DIA else "bsr"


# ---------------------------------------------------------------- whether the arrays make a matrix

comptime _CHECKED_AT_ONCE = 1 << 16


def _first_of(found: List[Int]) -> Int:
    """The first block's find that is one, or -1."""
    for b in range(len(found)):  # small-loop(a verdict a block of 65536 numbers)
        if found[b] >= 0:
            return found[b]
    return -1


def narrowed(words: List[UInt64], mut dst: List[Int32]) -> Int:
    """`dst` becomes the int64 numbers as int32; the place of the first that does not fit one, or -1."""
    dst = List[Int32](length=len(words), fill=Int32(0))
    var found = List[Int](length=(len(words) + _CHECKED_AT_ONCE - 1) // _CHECKED_AT_ONCE, fill=-1)

    def block(b: Int) {mut dst, mut found, imm words}:
        for k in range(b * _CHECKED_AT_ONCE, min((b + 1) * _CHECKED_AT_ONCE, len(words))):  # the block's numbers
            dst[k] = words[k].cast[DType.int32]()  # (the low 32 bits)
            if UInt64(Int(dst[k])) != words[k] and found[b] < 0:
                found[b] = k

    host_items(block, len(found), 4 * len(words))
    return _first_of(found)


def _first_outside(values: List[Int32], bound: Int) -> Int:
    """The place of the first number that is not one of 0 .. bound - 1, or -1."""
    var found = List[Int](length=(len(values) + _CHECKED_AT_ONCE - 1) // _CHECKED_AT_ONCE, fill=-1)

    def block(b: Int) {mut found, imm values, imm bound}:
        for k in range(b * _CHECKED_AT_ONCE, min((b + 1) * _CHECKED_AT_ONCE, len(values))):  # the block's numbers
            if values[k] < 0 or Int(values[k]) >= bound:
                found[b] = k
                return

    host_items(block, len(found), 2 * len(values))
    return _first_of(found)


def _first_fall(values: List[Int32]) -> Int:
    """The place of the first number below the one before it, or -1."""
    var found = List[Int](length=(len(values) + _CHECKED_AT_ONCE - 1) // _CHECKED_AT_ONCE, fill=-1)

    def block(b: Int) {mut found, imm values}:
        for k in range(max(b * _CHECKED_AT_ONCE, 1), min((b + 1) * _CHECKED_AT_ONCE, len(values))):  # the block's numbers
            if values[k] < values[k - 1]:
                found[b] = k
                return

    host_items(block, len(found), 2 * len(values))
    return _first_of(found)


def _outside(name: String, values: List[Int32], bound: Int) -> String:
    var at = _first_outside(values, bound)
    if at < 0:
        return String()
    return "the number " + String(Int(values[at])) + " in '" + name + "', outside a matrix of " + String(bound)


def matrix_misfit(made: Made) -> String:
    """Why the arrays are no matrix of their format and shape, as words after "holds", or nothing. Every length, offset and
    index a reader of the matrix would follow is held against what is there: the one check of a file read and of the arrays
    a caller gives to be written."""
    var rank = len(made.data_shape)
    var entries = made.data_shape[0] if rank > 0 else 0
    if made.format == SP_COO:
        if rank != 1 or len(made.row) != entries or len(made.col) != entries:
            return "'row', 'col' and 'data' of different lengths"
        var why = _outside("row", made.row, made.rows)
        if why.byte_length() > 0:
            return why^
        return _outside("col", made.col, made.cols)
    if made.format == SP_DIA:
        if rank != 2 or len(made.offsets) != entries:
            return String(len(made.offsets)) + " offsets for the diagonals of 'data'"
        var ordered = made.offsets.copy()
        sort(ordered)
        for k in range(1, len(ordered)):  # small-loop(the diagonals)
            if ordered[k] == ordered[k - 1]:
                return "the diagonal " + String(Int(ordered[k])) + " twice in 'offsets'"
        return String()
    var height = 1
    var width = 1
    if made.format == SP_BSR and rank == 3:
        height = made.data_shape[1]
        width = made.data_shape[2]
    if rank != (3 if made.format == SP_BSR else 1) or len(made.indices) != entries or height < 1 or width < 1:
        return "'indices' and 'data' that do not go together"
    if made.rows % height != 0 or made.cols % width != 0:
        return "blocks that do not fill its shape"
    var lines = made.cols if made.format == SP_CSC else made.rows // height
    if len(made.indptr) != lines + 1 or made.indptr[0] != 0 or Int(made.indptr[lines]) != len(made.indices):
        return "an 'indptr' that does not fit its shape and 'indices'"
    var fall = _first_fall(made.indptr)
    if fall >= 0:
        return "an 'indptr' that falls at " + String(fall)
    return _outside("indices", made.indices, made.rows if made.format == SP_CSC else made.cols // width)


# ---------------------------------------------------------------- writing


struct _Member(Movable):
    """One member: its name, its .npy bytes, and what the ZIP records say of it."""
    var name: String
    var plain: List[UInt8]
    var packed: List[UInt8]
    var crc: UInt32
    var size: Int
    var error: String

    def __init__(out self, var name: String, descr: String, shape: List[Int], data: List[UInt8]):
        self.name = name^
        var text = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + npy_shape_text(shape) + ", }"
        if len(shape) > 0:
            for _ in range(_GROWTH_DIGITS - String(shape[0]).byte_length()):  # small-loop(the header's padding)
                text += " "
        var length = text.byte_length() + 1
        var pad = 64 - ((10 + length) % 64)
        self.plain = [UInt8(147), UInt8(78), UInt8(85), UInt8(77), UInt8(80), UInt8(89), UInt8(1), UInt8(0)]  # \x93NUMPY 1.0
        archive_uint(self.plain, UInt64(length + pad), 2)
        self.plain.extend(archive_text_bytes(text))
        for _ in range(pad):  # small-loop(the header's padding)
            self.plain.append(UInt8(32))
        self.plain.append(UInt8(10))
        self.plain.extend(Span(data))
        self.packed = List[UInt8]()
        self.crc = 0
        self.size = len(self.plain)
        self.error = String()

    def close(mut self, library: Int, compressed: Bool) raises:
        """The checksum, and the deflated bytes."""
        self.crc = archive_crc32(library, 0, Int(self.plain.unsafe_ptr()), len(self.plain))
        if compressed:
            self.packed = mi_deflate(self.plain, -15, -1)
        else:
            swap(self.packed, self.plain)


def _bytes_of[dt: DType, //](values: List[Scalar[dt]]) -> List[UInt8]:
    """The numbers' bytes, the least first."""
    comptime width = 4 if dt == DType.int32 or dt == DType.uint32 else 8
    var got = List[UInt8](length=len(values) * width, fill=UInt8(0))

    def one(k: Int) {mut got, imm values}:
        var w = UInt64(Int(values[k])) if dt == DType.int32 else values[k].cast[DType.uint64]()
        for b in range(width):  # small-loop(a number's bytes)
            got[k * width + b] = UInt8((w >> UInt64(8 * b)) & 255)

    host_items(one, len(values), width * len(values))
    return got^


def _data_member(made: Made, dtype: Int) -> _Member:
    """`data` in its dtype: the values are held as float64 bits or int64 (formats/sparse_values.mojo)."""
    var n = len(made.data)
    var shape = made.data_shape.copy()
    if dtype == FN_F64 or dtype == FN_I64:
        return _Member("data", "<f8" if dtype == FN_F64 else "<i8", shape, _bytes_of(made.data))
    var narrow = List[UInt32](length=n, fill=UInt32(0))
    var real = dtype == FN_F32

    def one(k: Int) {mut narrow, imm made, imm real}:
        narrow[k] = word_of_f32(made.data[k]) if real else UInt32(made.data[k] & UInt64(0xFFFFFFFF))

    host_items(one, n, n)
    return _Member("data", "<f4" if real else "<i4", shape, _bytes_of(narrow))


def _index_member(var name: String, values: List[Int32]) -> _Member:
    return _Member(name^, "<i4", [len(values)], _bytes_of(values))


def _record(mut dst: List[UInt8], member: _Member, method: Int, offset: Int, central: Bool):
    """A member's local header, or its entry in the directory."""
    var name = archive_text_bytes(member.name + ".npy")
    var wide = List[UInt64]()
    if central:
        if member.size > _ZIP32_MOST or len(member.packed) > _ZIP32_MOST:
            wide.append(UInt64(member.size))
            wide.append(UInt64(len(member.packed)))
        if offset > _ZIP32_MOST:
            wide.append(UInt64(offset))
    archive_uint(dst, UInt64(0x02014B50 if central else 0x04034B50), 4)
    if central:
        archive_uint(dst, UInt64((3 << 8) | 45), 2)  # made on Unix, by version 4.5
    for word in [45, 0, method, 0, 33]:  # small-loop(the version, the flags, the method, midnight of 1980-01-01)
        archive_uint(dst, UInt64(word), 2)
    archive_uint(dst, UInt64(member.crc), 4)
    var there = not central or len(wide) > 1  # (the sizes stand in the ZIP64 field)
    archive_uint(dst, UInt64(0xFFFFFFFF) if there else UInt64(len(member.packed)), 4)
    archive_uint(dst, UInt64(0xFFFFFFFF) if there else UInt64(member.size), 4)
    archive_uint(dst, UInt64(len(name)), 2)
    if not central:
        archive_uint(dst, 20, 2)
        dst.extend(Span(name))
        archive_uint(dst, 1, 2)
        archive_uint(dst, 16, 2)
        archive_uint(dst, UInt64(member.size), 8)
        archive_uint(dst, UInt64(len(member.packed)), 8)
        return
    archive_uint(dst, UInt64(4 + 8 * len(wide) if len(wide) > 0 else 0), 2)
    for _ in range(3):  # small-loop(the comment, the disk, the inner attributes)
        archive_uint(dst, 0, 2)
    archive_uint(dst, UInt64(0o600 << 16), 4)
    archive_uint(dst, UInt64(0xFFFFFFFF) if offset > _ZIP32_MOST else UInt64(offset), 4)
    dst.extend(Span(name))
    if len(wide) > 0:
        archive_uint(dst, 1, 2)
        archive_uint(dst, UInt64(8 * len(wide)), 2)
        for k in range(len(wide)):  # small-loop(the words that need 64 bits)
            archive_uint(dst, wide[k], 8)


def npz_bytes(made: Made, dtype: Int, compressed: Bool) raises -> List[UInt8]:
    """The whole file."""
    var members = List[_Member]()
    if made.format == SP_DIA:
        members.append(_index_member("offsets", made.offsets))
    elif made.format == SP_COO:
        members.append(_index_member("row", made.row))
        members.append(_index_member("col", made.col))
    else:
        members.append(_index_member("indices", made.indices))
        members.append(_index_member("indptr", made.indptr))
    members.append(_Member("format", "|S3", List[Int](), archive_text_bytes(format_name(made.format))))
    var shape: List[Int64] = [Int64(made.rows), Int64(made.cols)]
    members.append(_Member("shape", "<i8", [2], _bytes_of(shape)))
    members.append(_data_member(made, dtype))
    var yes: List[UInt8] = [UInt8(1)]
    members.append(_Member("_is_array", "|b1", List[Int](), yes))
    var library = archive_zlib()

    def close(k: Int) {mut members, imm library, imm compressed}:
        try:
            members[k].close(library, compressed)
        except problem:
            members[k].error = String(problem)

    host_parallelize(close, len(members))
    var method = 8 if compressed else 0
    var file = List[UInt8]()
    var offsets = List[Int]()
    for k in range(len(members)):  # driver-loop: over the members of the file
        if members[k].error.byte_length() > 0:
            raise Error(members[k].error)
        offsets.append(len(file))
        _record(file, members[k], method, len(file), False)
        file.extend(Span(members[k].packed))
    var directory = len(file)
    for k in range(len(members)):  # driver-loop: over the members of the file
        _record(file, members[k], method, offsets[k], True)
    file.extend(archive_footer(len(members), directory, len(file)))
    return file^


def npz_path(path: String) -> String:
    """numpy's rule: a path without the ending gets it."""
    return path if path.endswith(".npz") else path + ".npz"


def npz_save(path: String, made: Made, dtype: Int, compressed: Bool) raises:
    mi_write_file(npz_path(path), npz_bytes(made, dtype, compressed))


# ---------------------------------------------------------------- reading


struct Loaded(Movable):
    var made: Made
    var dtype: Int

    def __init__(out self, var made: Made, dtype: Int):
        self.made = made^
        self.dtype = dtype


def _refused(path: String, why: String) -> Error:
    return Error("ValueError: mojolearn.sparse.load_npz: '" + path + "' " + why)


def _member(members: List[NativeArchiveDecoded], name: String, path: String) raises -> Int:
    var at = native_archive_field_index(members, name)
    if at < 0:
        raise _refused(path, "holds no array '" + name + "', which its format has")
    if members[at].layout.kind != 0:
        raise _refused(path, "holds text where the numbers '" + name + "' belong")
    return at


@always_inline
def _word(bytes: Span[UInt8, _], at: Int, width: Int) -> UInt64:
    var w = UInt64(0)
    for b in range(width):  # small-loop(a number's bytes)
        w |= UInt64(bytes[at + b]) << UInt64(8 * b)
    return w


def _numbers(member: NativeArchiveDecoded, dtype: Int) -> List[UInt64]:
    """The member's numbers, row by row, as this family holds values: float64 bits or int64."""
    var n = member.layout.count
    var width = member.layout.width
    var got = List[UInt64](length=n, fill=UInt64(0))
    var bytes = fn_lent[DType.uint8](member.layout.payload.address, n * width)
    var signed = member.layout.dtype == "<i4"
    var extents = member.layout.shape.copy()
    var steps = List[Int]()  # the distance along each axis in the file, the first axis fastest, where that is the order
    if member.layout.fortran and len(extents) > 1:
        var step = 1
        for d in range(len(extents)):  # small-loop(the member's axes)
            steps.append(step)
            step *= extents[d]

    def one(k: Int) {mut got, imm bytes, imm extents, imm steps, imm width, imm signed, imm dtype}:
        var at = k
        if len(steps) > 0:
            var rest = k
            at = 0
            for d in range(len(steps) - 1, -1, -1):  # small-loop(the member's axes; none is 0 where there is a number)
                at += (rest % extents[d]) * steps[d]
                rest = rest // extents[d]
        var w = _word(bytes, at * width, width)
        if dtype == FN_F32:
            w = word_of_f64(UInt32(w))
        elif signed and (w >> 31) != 0:
            w |= UInt64(0xFFFFFFFF00000000)
        got[k] = w

    host_items(one, n, 8 * n)
    return got^


def _whole(member: NativeArchiveDecoded, name: String, path: String) raises:
    """The member's numbers are int32 or int64 ones: a float's bits are never read as a size or an index."""
    var dtype = member.layout.dtype
    if dtype != "<i4" and dtype != "<i8":
        raise _refused(path, "holds '" + name + "' as " + dtype + ", not as int32 or int64")


def _indices(member: NativeArchiveDecoded, name: String, path: String) raises -> List[Int32]:
    _whole(member, name, path)
    if len(member.layout.shape) != 1 and name != "coords":
        raise _refused(path, "holds '" + name + "' as an array of " + String(len(member.layout.shape)) + " dimensions, not of 1")
    var words = _numbers(member, FN_I64)
    var got = List[Int32]()
    if narrowed(words, got) >= 0:
        raise _refused(path, "holds '" + name + "' with a number that does not fit an int32")
    return got^


comptime _LETTERS = 16  # more than any format's name has


def _format_of(member: NativeArchiveDecoded, path: String) raises -> Int:
    """The format the file names: one short ASCII word, else refused before a letter of it is used."""
    var letters = List[Int]()
    if len(member.texts) != 1:
        raise _refused(path, "does not name its format in one word")
    if member.layout.kind == 1:  # (a text of an older file)
        for k in range(min(len(member.texts[0].points), _LETTERS)):  # small-loop(the format's letters)
            letters.append(Int(member.texts[0].points[k]))
    else:
        for k in range(min(member.texts[0].bytes.size, _LETTERS)):  # small-loop(the format's letters)
            letters.append(member.texts[0].bytes.byte(k))
    var word = String()
    for k in range(len(letters)):  # small-loop(the format's letters)
        if letters[k] < 32 or letters[k] > 126 or len(letters) == _LETTERS:
            raise _refused(path, "does not name its format in one word")
        word += chr(letters[k])
    for format in [SP_CSR, SP_CSC, SP_COO, SP_DIA, SP_BSR]:  # small-loop(the formats)
        if word == format_name(format):
            return format
    raise Error("NotImplementedError: mojolearn.sparse.load_npz: '" + path + "' names the format '" + word
                + "'; a file holds 'csr', 'csc', 'coo', 'dia' or 'bsr'")


def npz_load(path: String) raises -> Loaded:
    """The matrix in the file at `path`: a file SciPy or this library wrote."""
    return npz_read(mi_file_bytes(path, "FileNotFoundError: [Errno 2] No such file or directory: '" + path + "'"), path)


def npz_read(raw: List[UInt8], path: String) raises -> Loaded:
    """The matrix in the bytes of a file, `path` its name in a refusal.

    THE BYTES ARE NOT TRUSTED. The core's reader checks each record of the archive against the bytes there are, a member's
    size and checksum, that deflated bytes give no more than the directory says and no more than deflate can (1032 to 1),
    and that a .npy header's shape times its element is what the member holds: so no array here is larger than the file
    backs. This function then takes a number as a size or an index only from an integer array, and `matrix_misfit` holds
    the arrays against each other and the shape before a matrix is made of them."""
    var members: List[NativeArchiveDecoded]
    try:
        members = native_archive_read(ArchiveSpan(Int(raw.unsafe_ptr()), len(raw)), ARCHIVE_C_PYTHON_MINOR, ARCHIVE_C_PYTHON_MICRO)
    except error:
        raise Error(archive_codec_classed("mojolearn: load_npz: '" + path + "': " + String(error)))
    var named = native_archive_field_index(members, "format")
    if named < 0:
        raise Error("ValueError: The file " + path + " does not contain a sparse array or matrix.")
    var format = _format_of(members[named], path)
    var shape_at = _member(members, "shape", path)
    _whole(members[shape_at], "shape", path)
    if len(members[shape_at].layout.shape) != 1 or members[shape_at].layout.count != 2:
        raise _refused(path, "holds a 'shape' of " + String(members[shape_at].layout.count) + " numbers; a matrix has 2")
    var shape = _numbers(members[shape_at], FN_I64)
    for k in range(2):  # small-loop(the shape)
        if shape[k] > UInt64(2147483646):
            raise _refused(path, "holds a shape that int32 indices do not count")
    var made = Made(format, Int(shape[0]), Int(shape[1]))
    var data_at = _member(members, "data", path)
    var stored = members[data_at].layout.dtype
    var dtype = FN_I64
    if stored == "<f4":
        dtype = FN_F32
    elif stored == "<f8":
        dtype = FN_F64
    elif stored == "<i4":
        dtype = FN_I32
    elif stored == "<f2":
        raise Error("TypeError: mojolearn.sparse.load_npz: '" + path + "' holds float16 numbers; float32, float64 and integers "
                    + "are read")
    made.data = _numbers(members[data_at], dtype)
    made.data_shape = members[data_at].layout.shape.copy()
    if format == SP_COO:
        if native_archive_field_index(members, "coords") >= 0:
            var at = _member(members, "coords", path)
            if len(members[at].layout.shape) != 2 or members[at].layout.shape[0] != 2:
                raise _refused(path, "holds 'coords' that are not the two lines of a matrix' entries")
            var both = _indices(members[at], "coords", path)
            made.row.extend(Span(both)[: len(both) // 2])
            made.col.extend(Span(both)[len(both) // 2 :])
        else:
            made.row = _indices(members[_member(members, "row", path)], "row", path)
            made.col = _indices(members[_member(members, "col", path)], "col", path)
    elif format == SP_DIA:
        made.offsets = _indices(members[_member(members, "offsets", path)], "offsets", path)
    else:
        made.indices = _indices(members[_member(members, "indices", path)], "indices", path)
        made.indptr = _indices(members[_member(members, "indptr", path)], "indptr", path)
    _ = len(raw)  # (a stored member is a view of the file's bytes)
    var why = matrix_misfit(made)
    if why.byte_length() > 0:
        raise _refused(path, "holds " + why)
    return Loaded(made^, dtype)
