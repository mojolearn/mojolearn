# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A .npz FILE OF A SPARSE MATRIX IS NOT TRUSTED (audit w1000a; formats/sparse_npz.mojo `npz_read`).

The matrix of the csr cases, by hand (3 x 2):   [  0  1.5 ]
                                                [ -2  0   ]
                                                [  0  4   ]
its arrays: indptr 0 1 2 3, indices 1 0 1, data 1.5 -2 4.

  formats    each of the five formats goes through the file's bytes, stored and deflated, unchanged
  cut        a file cut anywhere is refused
  arrays     arrays that are no matrix, in a file that is whole: an index outside the shape or below 0, offsets that fall,
             stop short or run past the entries, blocks that do not fill the shape, a diagonal twice
  headers    a member's header that lies, its checksum made good again: more numbers than there are bytes, a shape that is no
             shape, floats for indices, a format in letters that are not ASCII
  directory  a size that the deflated bytes cannot give, an offset past the file

Independent units, run by TestSuite."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.d64_words import dw
from core.fn_entry_kit import FN_F64
from core.native_archive_write import archive_crc32, archive_zlib
from formats.sparse_make_run import Made, SP_BSR, SP_COO, SP_CSC, SP_CSR, SP_DIA
from formats.sparse_npz import npz_bytes, npz_read


def _words(values: List[Float64]) -> List[UInt64]:
    var got = List[UInt64]()
    for k in range(len(values)):  # small-loop(a fixture's values)
        got.append(dw(values[k]))
    return got^


def _csr() -> Made:
    var made = Made(SP_CSR, 3, 2)
    made.indptr = [0, 1, 2, 3]
    made.indices = [1, 0, 1]
    made.data = _words([1.5, -2.0, 4.0])
    made.data_shape = [3]
    return made^


def _bsr() -> Made:
    """[[1, 2, 0, 0], [0, 0, 3, 0]] in blocks of 1 x 2."""
    var made = Made(SP_BSR, 2, 4)
    made.indptr = [0, 1, 2]
    made.indices = [0, 1]
    made.data = _words([1.0, 2.0, 3.0, 0.0])
    made.data_shape = [2, 1, 2]
    return made^


def _dia() -> Made:
    """[[1, 4, 0], [0, 2, 5]]: the diagonals 0 and 1, the second from column 1."""
    var made = Made(SP_DIA, 2, 3)
    made.offsets = [0, 1]
    made.data = _words([1.0, 2.0, 0.0, 0.0, 4.0, 5.0])
    made.data_shape = [2, 3]
    return made^


def _coo() -> Made:
    var made = Made(SP_COO, 3, 2)
    made.row = [2, 0]
    made.col = [1, 1]
    made.data = _words([4.0, 1.5])
    made.data_shape = [2]
    return made^


def _ints_are(got: List[Int32], want: List[Int32], what: String) raises:
    require(len(got) == len(want), what + ": the length")
    for k in range(len(want)):  # small-loop(a fixture's values)
        require(got[k] == want[k], what + " at " + String(k))


def _comes_back(made: Made, what: String) raises:
    """The arrays through a file's bytes, stored and deflated."""
    for compressed in range(2):  # small-loop(stored, deflated)
        var loaded = npz_read(npz_bytes(made, FN_F64, compressed == 1), what)
        require(loaded.dtype == FN_F64 and loaded.made.format == made.format, what + ": the dtype and the format")
        require(loaded.made.rows == made.rows and loaded.made.cols == made.cols, what + ": the shape")
        _ints_are(loaded.made.indptr, made.indptr, what + " indptr")
        _ints_are(loaded.made.indices, made.indices, what + " indices")
        _ints_are(loaded.made.row, made.row, what + " row")
        _ints_are(loaded.made.col, made.col, what + " col")
        _ints_are(loaded.made.offsets, made.offsets, what + " offsets")
        require(len(loaded.made.data) == len(made.data), what + ": the values' count")
        for k in range(len(made.data)):  # small-loop(a fixture's values)
            require(loaded.made.data[k] == made.data[k], what + " data at " + String(k))


def test_every_format_comes_back() raises:
    _comes_back(_csr(), "csr")
    var turned = _csr()  # (the same arrays by columns: the 2 x 3 transpose)
    turned.format = SP_CSC
    turned.rows = 2
    turned.cols = 3
    _comes_back(turned, "csc")
    _comes_back(_coo(), "coo")
    _comes_back(_dia(), "dia")
    _comes_back(_bsr(), "bsr")


# ---------------------------------------------------------------- refusals


def _said(file: List[UInt8]) -> String:
    """What the reader says of the bytes; nothing where it takes them."""
    try:
        _ = npz_read(file, "case.npz")
    except problem:
        return String(problem)
    return String("")


def _refused(made: Made, words: String) raises:
    """A whole file of arrays that are no matrix is refused, in these words among others."""
    var file: List[UInt8]
    file = npz_bytes(made, FN_F64, True)
    var said = _said(file)
    require(said.startswith("ValueError") and said.find(words) >= 0, "expected '" + words + "', got '" + said + "'")


def test_a_cut_file() raises:
    var file = npz_bytes(_csr(), FN_F64, True)
    for n in range(0, len(file), 7):  # small-loop(a file of about 1500 bytes)
        var part = List[UInt8]()
        part.extend(Span(file)[0:n])
        require(_said(part).byte_length() > 0, "a file cut to " + String(n) + " bytes")


def test_an_index_outside() raises:
    var made = _csr()
    made.indices[2] = 2  # (two columns: 0 and 1)
    _refused(made, "the number 2 in 'indices', outside a matrix of 2")
    made.indices[2] = -1
    _refused(made, "the number -1 in 'indices'")
    var pairs = _coo()
    pairs.row[0] = 3
    _refused(pairs, "the number 3 in 'row', outside a matrix of 3")
    var blocks = _bsr()
    blocks.indices[1] = 2  # (four columns are two blocks)
    _refused(blocks, "the number 2 in 'indices', outside a matrix of 2")


def test_offsets_that_do_not_fit() raises:
    var made = _csr()
    made.indptr = [0, 2, 1, 3]
    _refused(made, "an 'indptr' that falls at 2")
    made.indptr = [0, 1, 2, 4]
    _refused(made, "an 'indptr' that does not fit")
    made.indptr = [1, 1, 2, 3]
    _refused(made, "an 'indptr' that does not fit")
    made.indptr = [0, 1, 3]
    _refused(made, "an 'indptr' that does not fit")
    made.indptr = List[Int32]()
    _refused(made, "an 'indptr' that does not fit")


def test_arrays_that_do_not_go_together() raises:
    var made = _csr()
    made.indices = [1, 0]
    _refused(made, "'indices' and 'data' that do not go together")
    var blocks = _bsr()
    blocks.cols = 3
    _refused(blocks, "blocks that do not fill its shape")
    var pairs = _coo()
    pairs.col = [1]
    _refused(pairs, "'row', 'col' and 'data' of different lengths")
    var lines = _dia()
    lines.offsets = [1, 1]
    _refused(lines, "the diagonal 1 twice in 'offsets'")
    lines.offsets = [0]
    _refused(lines, "1 offsets for the diagonals of 'data'")


# ---------------------------------------------------------------- bytes changed in a whole file


def _uint(file: List[UInt8], at: Int, width: Int) -> Int:
    var value = 0
    for k in range(width):  # small-loop(a number's bytes)
        value |= Int(file[at + k]) << (8 * k)
    return value


def _put(mut file: List[UInt8], at: Int, value: Int, width: Int):
    for k in range(width):  # small-loop(a number's bytes)
        file[at + k] = UInt8((value >> (8 * k)) & 255)


def _entry_of(file: List[UInt8], member: Int) -> Int:
    """Where the member's entry of the directory starts: the footer (22 bytes) says where the first one does."""
    var at = _uint(file, len(file) - 6, 4)
    for _ in range(member):  # small-loop(the members before it)
        at += 46 + _uint(file, at + 28, 2) + _uint(file, at + 30, 2) + _uint(file, at + 32, 2)
    return at


def _changed(var file: List[UInt8], member: Int, old: String, new: String) raises -> List[UInt8]:
    """A stored file with `old` in the member's bytes as `new`, of the same length, and its checksum made good again."""
    var entry = _entry_of(file, member)
    var head = _uint(file, entry + 42, 4)
    var start = head + 30 + _uint(file, head + 26, 2) + _uint(file, head + 28, 2)
    var size = _uint(file, entry + 24, 4)
    var a = old.as_bytes()
    var b = new.as_bytes()
    require(len(a) == len(b), "the test's own words are of one length")
    var found = -1
    for at in range(start, start + size - len(a) + 1):  # small-loop(a member of about 140 bytes)
        var same = True
        for k in range(len(a)):  # small-loop(the word)
            same = same and file[at + k] == a[k]
        if same and found < 0:
            found = at
    require(found >= 0, "'" + old + "' stands in the member")
    for k in range(len(b)):  # small-loop(the word)
        file[found + k] = b[k]
    _reseal(file, entry, start, size)
    return file^


def _reseal(mut file: List[UInt8], entry: Int, start: Int, size: Int) raises:
    var crc = archive_crc32(archive_zlib(), 0, Int(file.unsafe_ptr()) + start, size)
    _put(file, entry + 16, Int(crc), 4)


def _refused_bytes(file: List[UInt8], words: String) raises:
    var said = _said(file)
    require(said.find(words) >= 0, "expected '" + words + "', got '" + said + "'")


def test_a_header_that_lies() raises:
    # (members in the file's order: 0 indices, 1 indptr, 2 format, 3 shape, 4 data)
    _refused_bytes(_changed(npz_bytes(_csr(), FN_F64, False), 0, "(3,)", "(9,)"), "does not hold the bytes")
    _refused_bytes(_changed(npz_bytes(_csr(), FN_F64, False), 0, "(3,)", "(-,)"), "npy shape")
    _refused_bytes(_changed(npz_bytes(_csr(), FN_F64, False), 0, "<i4", "<f4"), "holds 'indices' as <f4")
    _refused_bytes(_changed(npz_bytes(_csr(), FN_F64, False), 3, "<i8", "<f8"), "holds 'shape' as <f8")
    _refused_bytes(_changed(npz_bytes(_csr(), FN_F64, False), 2, "|S3", "|S2"), "names the format 'cs'")
    _refused_bytes(_changed(npz_bytes(_csr(), FN_F64, False), 2, "csr", "xyz"), "names the format 'xyz'")


def test_a_format_that_is_no_ascii() raises:
    var file = npz_bytes(_csr(), FN_F64, False)
    var entry = _entry_of(file, 2)
    var head = _uint(file, entry + 42, 4)
    var start = head + 30 + _uint(file, head + 26, 2) + _uint(file, head + 28, 2)
    var size = _uint(file, entry + 24, 4)
    var at = start + size - 3  # the word 'csr', the member's last three bytes
    file[at] = file[at] | UInt8(128)  # (its low seven bits are still a 'c')
    _reseal(file, entry, start, size)
    _refused_bytes(file, "does not name its format in one word")


def test_a_shape_that_is_too_large() raises:
    # the shape's first number, 3, with a bit above the 32nd: 3 + 2^40 rows
    var file = npz_bytes(_csr(), FN_F64, False)
    var entry = _entry_of(file, 3)
    var head = _uint(file, entry + 42, 4)
    var start = head + 30 + _uint(file, head + 26, 2) + _uint(file, head + 28, 2)
    var size = _uint(file, entry + 24, 4)
    file[start + size - 16 + 5] = 1
    _reseal(file, entry, start, size)
    _refused_bytes(file, "a shape that int32 indices do not count")


def test_a_directory_that_lies() raises:
    # deflated bytes give at most 1032 times their count: 2^31 - 1 bytes are not made of a member of about 100
    var file = npz_bytes(_csr(), FN_F64, True)
    _put(file, _entry_of(file, 0) + 24, 2147483647, 4)
    _refused_bytes(file, "length differs from its directory")
    # one byte fewer than the member has
    var less = npz_bytes(_csr(), FN_F64, True)
    var entry = _entry_of(less, 0)
    _put(less, entry + 24, _uint(less, entry + 24, 4) - 1, 4)
    _refused_bytes(less, "length differs from its directory")
    # a member that starts past the file's end
    var past = npz_bytes(_csr(), FN_F64, True)
    _put(past, _entry_of(past, 1) + 42, 2000000000, 4)
    require(_said(past).byte_length() > 0, "a member past the end of the file")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
