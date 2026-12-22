# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane w631 (formats/hdf5_write.mojo, formats/h5ad_write.mojo): the .h5ad writer judged by OUR
reader (formats/hdf5_file.mojo .. hdf5_data.mojo, formats/h5ad_read.mojo), which parses every structure the writer
emits field by field and verifies every metadata checksum.

THE FIXTURE (light: 2 cells, 3 genes) is read_h5ad's own element form, built here by hand, every AnnData element form
once: X dense float32 (2, 3); layers/counts a CSR float32; obs a dataframe (index c0, c1) with a categorical
cell_type (B, T; codes 0, 1), an int32 n, a bool flag (written as h5py's bool, read back as uint8 with the same bytes),
a string column name (distinct values: no conversion), a nullable-integer score (mask written bool); var a dataframe
(index g0, g1, g2) with no columns (column-order: the empty float64 array); obsm/X_pca float64 (2, 2); obsp/distances
a CSR float64; varm/PCs float32 (3, 1); uns/n an int64 scalar, uns/title a string scalar, uns/neighbors/params/k a
nested dict's int64 scalar; raw/X a CSC float32 and raw/var a dataframe. Every expected value is the fixture's own
(the round trip: the file read back gives every field bit for bit), or worked by hand (as_dense, the conversion).

Each test a few calls. The fault arms (tools/identity_lanes/native_faults.checks, lane w631):
formats/sabotage/h5w_vlen_index.patch (test_round_trip_every_form), formats/sabotage/h5w_gather_row.patch
(test_gzip_round_trip), formats/sabotage/h5ad_categorize_codes.patch (test_convert_strings),
formats/sabotage/h5ad_densify_major.patch (test_as_dense)."""
from std.testing import TestSuite
from std.os import getenv, remove
from std.ffi import external_call
from checks.native_tests.testsuite_cases import require as _require
from core.fn_entry_kit import FN_I32, FN_I64, FN_F64, FN_F32, FN_U8, FN_TEXT
from core.member_dtypes import MEMBER_BOOL, MEMBER_I8
from core.result_store import ResultArray
from formats.hdf5_file import h5_open
from formats.h5ad_read import H5adRead, h5ad_element
from formats.h5ad_write import (
    H5adElement, H5adWriteOptions, h5ad_elements_add, h5ad_write, h5ad_compression_level, h5ad_as_dense,
)


def _base(name: String) -> String:
    return (getenv("TMPDIR", "/tmp") + "/mojolearn-check-h5ad-write-" + String(Int(external_call["getpid", Int32]()))
            + "-" + name)


def _drop(path: String):
    try:
        remove(path)
    except:
        pass


# ---- fields in read_h5ad's form


def _words(dtype: Int, values: List[Float64]) -> List[UInt8]:
    """`values` as little-endian words of `dtype` (float32, float64, int32, int64, uint8 / bool)."""
    var item = 1 if (dtype == FN_U8 or dtype == MEMBER_BOOL) else (4 if (dtype == FN_F32 or dtype == FN_I32) else 8)
    var out = List[UInt8](length=max(len(values) * item, 1), fill=UInt8(0))
    var at = Int(out.unsafe_ptr())
    for k in range(len(values)):  # small-loop(a fixture's few values)
        if dtype == FN_F32:
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[k] = Float32(values[k])
        elif dtype == FN_F64:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[k] = values[k]
        elif dtype == FN_I32:
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[k] = Int32(Int(values[k]))
        elif dtype == FN_I64:
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[k] = Int64(Int(values[k]))
        else:
            out[k] = UInt8(Int(values[k]))
    return out^


def _num(name: String, dtype: Int, rank: Int, rows: Int, cols: Int, values: List[Float64]) -> ResultArray:
    return ResultArray(name.copy(), dtype, rank, rows, cols, _words(dtype, values))


def _text(name: String, values: List[String]) -> ResultArray:
    var data = List[UInt8]()
    for i in range(len(values)):  # small-loop(a fixture's few values)
        var b = values[i].as_bytes()
        for k in range(len(b)):  # small-loop(one value's bytes)
            data.append(b[k])
        data.append(UInt8(0))
    return ResultArray(name.copy(), FN_TEXT, 1, len(values), 0, data^)


struct _Source(Movable):
    var keys: List[String]
    var kinds: List[String]
    var fields: List[ResultArray]

    def __init__(out self):
        self.keys = List[String]()
        self.kinds = List[String]()
        self.fields = List[ResultArray]()

    def element(mut self, key: String, kind: String):
        self.keys.append(key.copy())
        self.kinds.append(kind.copy())

    def field(mut self, var f: ResultArray):
        self.fields.append(f^)


def _fixture() -> _Source:
    """THE FIXTURE (module note)."""
    var s = _Source()
    s.element("X", "array")
    s.field(_num("X", FN_F32, 2, 2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    s.element("layers", "dict")
    s.element("layers/counts", "csr_matrix")
    s.field(_num("layers/counts.data", FN_F32, 1, 3, 0, [1.0, 2.0, 3.0]))
    s.field(_num("layers/counts.indices", FN_I64, 1, 3, 0, [0.0, 2.0, 1.0]))
    s.field(_num("layers/counts.indptr", FN_I64, 1, 3, 0, [0.0, 2.0, 3.0]))
    s.field(_num("layers/counts.shape", FN_I64, 1, 2, 0, [2.0, 3.0]))
    s.element("obs", "dataframe")
    s.field(_text("obs.index", [String("c0"), String("c1")]))
    s.field(_text("obs.columns", [String("cell_type"), String("n"), String("flag"), String("name"), String("score")]))
    s.element("obs/cell_type", "categorical")
    s.field(_num("obs/cell_type.codes", FN_I64, 1, 2, 0, [0.0, 1.0]))
    s.field(_text("obs/cell_type.categories", [String("B"), String("T")]))
    s.field(_num("obs/cell_type.ordered", FN_I64, 0, 1, 0, [0.0]))
    s.element("obs/n", "array")
    s.field(_num("obs/n", FN_I32, 1, 2, 0, [5.0, 7.0]))
    s.element("obs/flag", "array")
    s.field(_num("obs/flag", MEMBER_BOOL, 1, 2, 0, [1.0, 0.0]))
    s.element("obs/name", "string-array")
    s.field(_text("obs/name", [String("a"), String("bb")]))
    s.element("obs/score", "nullable-integer")
    s.field(_num("obs/score", FN_I64, 1, 2, 0, [3.0, 0.0]))
    s.field(_num("obs/score.mask", FN_U8, 1, 2, 0, [0.0, 1.0]))
    s.element("obsm", "dict")
    s.element("obsm/X_pca", "array")
    s.field(_num("obsm/X_pca", FN_F64, 2, 2, 2, [0.5, -1.5, 2.25, 1e300]))
    s.element("obsp", "dict")
    s.element("obsp/distances", "csr_matrix")
    s.field(_num("obsp/distances.data", FN_F64, 1, 2, 0, [0.75, 0.75]))
    s.field(_num("obsp/distances.indices", FN_I64, 1, 2, 0, [1.0, 0.0]))
    s.field(_num("obsp/distances.indptr", FN_I64, 1, 3, 0, [0.0, 1.0, 2.0]))
    s.field(_num("obsp/distances.shape", FN_I64, 1, 2, 0, [2.0, 2.0]))
    s.element("raw", "dict")
    s.element("raw/X", "csc_matrix")
    s.field(_num("raw/X.data", FN_F32, 1, 2, 0, [9.0, 8.0]))
    s.field(_num("raw/X.indices", FN_I64, 1, 2, 0, [1.0, 0.0]))
    s.field(_num("raw/X.indptr", FN_I64, 1, 4, 0, [0.0, 1.0, 1.0, 2.0]))
    s.field(_num("raw/X.shape", FN_I64, 1, 2, 0, [2.0, 3.0]))
    s.element("raw/var", "dataframe")
    s.field(_text("raw/var.index", [String("g0"), String("g1"), String("g2")]))
    s.field(_text("raw/var.columns", List[String]()))
    s.element("uns", "dict")
    s.element("uns/n", "numeric-scalar")
    s.field(_num("uns/n", FN_I64, 0, 1, 0, [5.0]))
    s.element("uns/neighbors", "dict")
    s.element("uns/neighbors/params", "dict")
    s.element("uns/neighbors/params/k", "numeric-scalar")
    s.field(_num("uns/neighbors/params/k", FN_I64, 0, 1, 0, [15.0]))
    s.element("uns/title", "string")
    s.field(_text("uns/title", [String("hé")]))
    s.element("var", "dataframe")
    s.field(_text("var.index", [String("g0"), String("g1"), String("g2")]))
    s.field(_text("var.columns", List[String]()))
    s.element("varm", "dict")
    s.element("varm/PCs", "array")
    s.field(_num("varm/PCs", FN_F32, 2, 3, 1, [0.1, 0.2, 0.3]))
    return s^


def _write(s: _Source, path: String, options: H5adWriteOptions) raises:
    var elements = List[H5adElement]()
    h5ad_elements_add(elements, s.keys, s.kinds, s.fields)
    h5ad_write(path, elements^, options)
    _ = len(s.fields)


def _read(path: String) raises -> H5adRead:
    var f = h5_open(path)
    var out = H5adRead()
    h5ad_element(f, out, String(""))
    return out^


def _find(fields: List[ResultArray], name: String) -> Int:
    for k in range(len(fields)):  # small-loop(the answer's fields)
        if fields[k].name == name:
            return k
    return -1


def _same(a: ResultArray, b: ResultArray, what: String) raises:
    """Field b (read back) equals field a (written): dtype (a bool read back as uint8, its bytes the same), rank,
    extents and every byte."""
    var dtype_a = FN_U8 if a.dtype == MEMBER_BOOL else a.dtype
    _require(b.dtype == dtype_a, what + ": dtype " + String(b.dtype) + ", written " + String(a.dtype))
    _require(b.rank == a.rank and b.rows == a.rows and b.cols == a.cols, what + ": shape (" + String(b.rank) + ", "
        + String(b.rows) + ", " + String(b.cols) + "), written (" + String(a.rank) + ", " + String(a.rows) + ", "
        + String(a.cols) + ")")
    var n = a.byte_count()
    _require(b.byte_count() == n, what + ": " + String(b.byte_count()) + " bytes, written " + String(n))
    for k in range(n):  # small-loop(a fixture field's bytes)
        if a.data[k] != b.data[k]:
            _require(False, what + ": byte " + String(k) + " differs")


def _round_trip(s: _Source, back: H5adRead) raises:
    """Every element written read back with its kind, and every field bit for bit (module note)."""
    _require(len(back.keys) == len(s.keys), "elements read back " + String(len(back.keys)) + ", written "
        + String(len(s.keys)))
    for k in range(len(s.keys)):  # small-loop(the fixture's elements)
        var found = -1
        for j in range(len(back.keys)):  # small-loop(the elements read back)
            if back.keys[j] == s.keys[k]:
                found = j
        _require(found >= 0, "element '" + s.keys[k] + "' not read back")
        _require(back.kinds[found] == s.kinds[k], "element '" + s.keys[k] + "': kind " + back.kinds[found]
            + ", written " + s.kinds[k])
    for k in range(len(s.fields)):  # small-loop(the fixture's fields)
        var j = _find(back.r.fields, s.fields[k].name)
        _require(j >= 0, "field '" + s.fields[k].name + "' not read back")
        _same(s.fields[k], back.r.fields[j], s.fields[k].name)


def test_round_trip_every_form() raises:
    """THE FIXTURE written with compression None and convert_strings_to_categoricals (its string columns are
    distinct: nothing converted), read back by our reader: every element and field equal, bit for bit."""
    var path = _base("roundtrip.h5ad")
    var s = _fixture()
    _write(s, path, H5adWriteOptions())
    var back = _read(path)
    _round_trip(s, back)
    _drop(path)
    # the offline AnnData check's input (tools/oracle/oracle_h5ad.py check): the same file kept where it is asked for
    var keep = getenv("MOJOLEARN_H5AD_KEEP", "")
    if keep.byte_length() > 0:
        _write(s, keep, H5adWriteOptions())


comptime ANNDATA_FIXTURE = "src/checks/native_tests/fixtures/h5ad/anndata_written.h5ad"


def test_anndata_written_fixture() raises:
    """A file REAL AnnData wrote (anndata 0.14.0 through h5py: superblock 0, symbol-table groups, its own heaps and
    datatypes; written once offline by tools/oracle/oracle_h5ad.py fixture --write from THE FIXTURE's values) read by
    our reader: every element and field of THE FIXTURE is there with its kind and the same values, bit for bit (a
    bool read as uint8; AnnData's int8 codes and int32 indices read as int64, as the reader widens them). AnnData
    writes empty dicts the fixture does not name (varp, raw/varm): those are extra elements, allowed. A missing file
    is red (AGENTS.md: never skipped)."""
    var s = _fixture()
    var back = _read(String(ANNDATA_FIXTURE))
    for k in range(len(s.keys)):  # small-loop(the fixture's elements)
        var found = -1
        for j in range(len(back.keys)):  # small-loop(the elements read)
            if back.keys[j] == s.keys[k]:
                found = j
        _require(found >= 0, "AnnData's file has no element '" + s.keys[k] + "'")
        _require(back.kinds[found] == s.kinds[k], "AnnData's '" + s.keys[k] + "': kind " + back.kinds[found]
            + ", the fixture's " + s.kinds[k])
    for k in range(len(s.fields)):  # small-loop(the fixture's fields)
        var j = _find(back.r.fields, s.fields[k].name)
        _require(j >= 0, "AnnData's file has no field '" + s.fields[k].name + "'")
        _same(s.fields[k], back.r.fields[j], "AnnData's " + s.fields[k].name)


def _file_bytes(path: String) raises -> List[UInt8]:
    with open(path, "r") as fh:
        return fh.read_bytes()


def test_bytes_deterministic() raises:
    """The same container written twice gives the same bytes (no time, a fixed layout), and the superblock says what
    the file is: signature, version 2, 8-byte offsets and lengths, base 0, its end of file address the file's length,
    the root group's header an "OHDR" version 2."""
    var a_path = _base("det-a.h5ad")
    var b_path = _base("det-b.h5ad")
    var s = _fixture()
    _write(s, a_path, H5adWriteOptions())
    _write(s, b_path, H5adWriteOptions())
    var a = _file_bytes(a_path)
    var b = _file_bytes(b_path)
    _require(len(a) == len(b), "two writes: " + String(len(a)) + " and " + String(len(b)) + " bytes")
    for k in range(len(a)):  # small-loop(the fixture file's bytes: a few kilobytes)
        if a[k] != b[k]:
            _require(False, "two writes differ at byte " + String(k))
    var sig: List[Int] = [0x89, 0x48, 0x44, 0x46, 0x0D, 0x0A, 0x1A, 0x0A]
    for k in range(8):  # small-loop(the signature)
        _require(Int(a[k]) == sig[k], "the HDF5 signature")
    _require(Int(a[8]) == 2 and Int(a[9]) == 8 and Int(a[10]) == 8, "superblock version 2, offsets and lengths of 8")
    var eof = 0
    var root = 0
    for k in range(8):  # small-loop(two address words)
        eof |= Int(a[28 + k]) << (8 * k)
        root |= Int(a[36 + k]) << (8 * k)
    _require(eof == len(a), "end of file address " + String(eof) + ", the file " + String(len(a)) + " bytes")
    _require(Int(a[root]) == ord("O") and Int(a[root + 1]) == ord("H") and Int(a[root + 2]) == ord("D")
             and Int(a[root + 3]) == ord("R") and Int(a[root + 4]) == 2, "the root's header: OHDR version 2")
    _drop(a_path)
    _drop(b_path)


def _many(n: Int) -> _Source:
    """X float64 (n, 1) = 0.5 k, and obs's index of n names "k<k>". At n = 140000: three global heap collections
    (65535 objects each); the index's records (2.24 MB) chunked by h5py's guess into 128 chunks of 1094 (more than
    the 64 of a node: a two-level chunk B-tree), X into 64 of 2188."""
    var s = _Source()
    var xs = List[Float64](capacity=n)
    var names = List[String](capacity=n)
    for k in range(n):  # small-loop(the fixture's values: built once)
        xs.append(0.5 * Float64(k))
        names.append("k" + String(k))
    s.element("X", "array")
    s.field(_num("X", FN_F64, 2, n, 1, xs))
    s.element("obs", "dataframe")
    s.field(_text("obs.index", names))
    s.field(_text("obs.columns", List[String]()))
    return s^


def test_gzip_round_trip() raises:
    """THE FIXTURE and a 140000-row container written with compression='gzip' (level 4: h5py's default), every
    non-scalar dataset chunked and deflated, read back equal, bit for bit (the deflated bytes are zlib's; the data
    are judged)."""
    var options = H5adWriteOptions()
    options.level = h5ad_compression_level(String("gzip"), True, 0, False)
    _require(options.level == 4, "gzip's default level 4")
    var path = _base("gzip.h5ad")
    var s = _fixture()
    _write(s, path, options)
    _round_trip(s, _read(path))
    _drop(path)
    var big = _many(140000)
    var big_path = _base("gzip-big.h5ad")
    _write(big, big_path, options)
    _round_trip(big, _read(big_path))
    var plain = _base("plain-big.h5ad")
    _write(big, plain, H5adWriteOptions())
    _round_trip(big, _read(plain))
    _drop(big_path)
    _drop(plain)


def test_convert_strings() raises:
    """convert_strings_to_categoricals (AnnData's default): obs's string column ["T", "B", "T"] is written as a
    categorical, categories ["B", "T"] (sorted), codes [1, 0, 1] (int8 in the file, read as int64), not ordered;
    ["x", "y", "z"] (all distinct) stays a string-array; with the option off both stay strings."""
    var s = _Source()
    s.element("obs", "dataframe")
    s.field(_text("obs.index", [String("c0"), String("c1"), String("c2")]))
    s.field(_text("obs.columns", [String("kind"), String("tag")]))
    s.element("obs/kind", "string-array")
    s.field(_text("obs/kind", [String("T"), String("B"), String("T")]))
    s.element("obs/tag", "string-array")
    s.field(_text("obs/tag", [String("x"), String("y"), String("z")]))
    var path = _base("convert.h5ad")
    _write(s, path, H5adWriteOptions())
    var back = _read(path)
    var kind = -1
    var tag = -1
    for j in range(len(back.keys)):  # small-loop(the elements read back)
        if back.keys[j] == "obs/kind":
            kind = j
        if back.keys[j] == "obs/tag":
            tag = j
    _require(kind >= 0 and back.kinds[kind] == "categorical", "obs/kind written as a categorical")
    _require(tag >= 0 and back.kinds[tag] == "string-array", "obs/tag (distinct) stays a string-array")
    ref codes = back.r.fields[_find(back.r.fields, "obs/kind.codes")]
    var cp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(codes.data.unsafe_ptr()))
    _require(codes.rows == 3 and cp[0] == 1 and cp[1] == 0 and cp[2] == 1, "codes [1, 0, 1]")
    ref cats = back.r.fields[_find(back.r.fields, "obs/kind.categories")]
    var want: List[UInt8] = [66, 0, 84, 0]
    _require(cats.dtype == FN_TEXT and cats.rows == 2 and len(cats.data) == 4, "two categories")
    for k in range(4):  # small-loop(the categories' bytes)
        _require(cats.data[k] == want[k], "categories ['B', 'T']")
    ref ordered = back.r.fields[_find(back.r.fields, "obs/kind.ordered")]
    _require(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(ordered.data.unsafe_ptr()))[0] == 0,
             "not ordered")
    var off = H5adWriteOptions()
    off.convert = False
    var off_path = _base("convert-off.h5ad")
    _write(s, off_path, off)
    _round_trip(s, _read(off_path))
    _drop(path)
    _drop(off_path)


def test_as_dense() raises:
    """as_dense=['X'] of a CSR (2, 3) with data [1, 2, 3, 4], indices [0, 2, 2, 1], indptr [0, 3, 4] (row 0 holds
    column 2 twice): the dense array scipy's toarray gives, duplicates summed: [[1, 0, 5], [0, 4, 0]] float32; the
    CSC of the same entries (indptr over columns [0, 1, 2, 4], indices [0, 1, 0, 0]) the same array."""
    var s = _Source()
    s.element("X", "csr_matrix")
    s.field(_num("X.data", FN_F32, 1, 4, 0, [1.0, 2.0, 3.0, 4.0]))
    s.field(_num("X.indices", FN_I32, 1, 4, 0, [0.0, 2.0, 2.0, 1.0]))
    s.field(_num("X.indptr", FN_I64, 1, 3, 0, [0.0, 3.0, 4.0]))
    s.field(_num("X.shape", FN_I64, 1, 2, 0, [2.0, 3.0]))
    var c = _Source()
    c.element("X", "csc_matrix")
    c.field(_num("X.data", FN_F32, 1, 4, 0, [1.0, 4.0, 2.0, 3.0]))
    c.field(_num("X.indices", FN_I64, 1, 4, 0, [0.0, 1.0, 0.0, 0.0]))
    c.field(_num("X.indptr", FN_I64, 1, 4, 0, [0.0, 1.0, 2.0, 4.0]))
    c.field(_num("X.shape", FN_I64, 1, 2, 0, [2.0, 3.0]))
    var options = H5adWriteOptions()
    var names: List[String] = [String("X")]
    options.as_dense = h5ad_as_dense(names)
    var want: List[Float32] = [1.0, 0.0, 5.0, 0.0, 4.0, 0.0]
    for which in range(2):  # small-loop(the CSR and the CSC form)
        var path = _base("dense-" + String(which) + ".h5ad")
        if which == 0:
            _write(s, path, options)
        else:
            _write(c, path, options)
        var back = _read(path)
        _require(len(back.keys) == 1 and back.kinds[0] == "array", "X written dense: one array")
        ref x = back.r.fields[_find(back.r.fields, "X")]
        _require(x.dtype == FN_F32 and x.rank == 2 and x.rows == 2 and x.cols == 3, "X float32 (2, 3)")
        var xp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(x.data.unsafe_ptr()))
        for k in range(6):  # small-loop(the dense values)
            _require(xp[k] == want[k], "X[" + String(k) + "] " + String(xp[k]) + ", want " + String(want[k]))
        _drop(path)


def test_refusals() raises:
    """The options refused in h5py's and AnnData's words: compression 'lzf' (no LZF encoder), an unknown filter,
    compression_opts alone, a gzip level of 10, as_dense of 'obsm/X_pca'; 'raw.X' read as 'raw/X'."""
    var texts = List[String]()
    try:
        _ = h5ad_compression_level(String("lzf"), True, 0, False)
    except error:
        texts.append(String(error))
    try:
        _ = h5ad_compression_level(String("szip"), True, 0, False)
    except error:
        texts.append(String(error))
    try:
        _ = h5ad_compression_level(String(""), False, 4, True)
    except error:
        texts.append(String(error))
    try:
        _ = h5ad_compression_level(String("gzip"), True, 10, True)
    except error:
        texts.append(String(error))
    try:
        var bad: List[String] = [String("obsm/X_pca")]
        _ = h5ad_as_dense(bad)
    except error:
        texts.append(String(error))
    _require(len(texts) == 5, "five refusals, got " + String(len(texts)))
    _require(texts[0].startswith("NotImplementedError: write_h5ad: compression='lzf'"), "lzf: " + texts[0])
    _require(texts[1] == "ValueError: Compression filter \"szip\" is unavailable", "szip: " + texts[1])
    _require(texts[2] == "TypeError: Compression method must be specified", "opts alone: " + texts[2])
    _require(texts[3] == "ValueError: GZIP setting must be an integer from 0-9, not 10", "level 10: " + texts[3])
    _require(texts[4] == "NotImplementedError: Currently, only `X` and `raw/X` are supported values in `as_dense`",
             "as_dense: " + texts[4])
    var raw: List[String] = [String("raw.X")]
    var mapped = h5ad_as_dense(raw)
    _require(len(mapped) == 1 and mapped[0] == "raw/X", "'raw.X' is 'raw/X'")
    _require(h5ad_compression_level(String(""), False, 0, False) == -1, "None: no compression")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
