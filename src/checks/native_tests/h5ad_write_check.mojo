# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane w631 (formats/hdf5_write.mojo, formats/h5ad_write.mojo), audited by lane w631a: the .h5ad
writer, driven the way write_h5ad drives it (a SingleCellData container, lane w630's formats/single_cell_data.mojo,
written by `h5ad_write_state`), judged three ways:
  1. OUR READER (formats/hdf5_file.mojo .. hdf5_data.mojo, formats/h5ad_read.mojo) reads the file back: it parses
     every structure the writer emits field by field and verifies every metadata checksum; every field read back
     equals the one written, bit for bit (the round trip);
  2. BYTES PINNED FROM THE SPECIFICATION, independent of our reader (test_datatype_bytes, test_bytes_deterministic):
     a writer and a reader that agreed on a wrong layout would pass 1, not this;
  3. VALUES WORKED BY HAND (as_dense, the string conversion, AnnData's default names, the refusals' words).
What only libhdf5 and AnnData themselves can judge (that THEY open our file) is the offline check
tools/oracle/oracle_h5ad.py: this check keeps its files where MOJOLEARN_H5AD_KEEP names (a path prefix) for it.

THE FIXTURE (light: 2 cells, 3 genes) is read_h5ad's own element form, built here by hand, every AnnData element form
once, and made a container by lane w630's `scd_from_h5ad` (the body read_h5ad answers with): X dense float32 (2, 3);
layers/counts a CSR float32; obs a dataframe (index c0, c1) with a categorical cell_type (B, T; codes 0, 1), an int32
n, a bool flag (written as h5py's bool, read back bool), a string column name (distinct values: no conversion), a
nullable-integer score (its uint8 mask written bool, read back bool); var a dataframe (index g0, g1, g2) with no
columns (column-order: the empty float64 array); obsm/X_pca float64 (2, 2); obsp/distances a CSR float64; varm/PCs
float32 (3, 1); uns/n an int64 scalar, uns/title a string scalar, uns/neighbors/params/k a nested dict's int64
scalar; raw/X a CSC float32 and raw/var a dataframe.

Each test a few calls. The fault arms (tools/identity_lanes/native_faults.checks, lane w631):
formats/sabotage/h5w_vlen_index.patch (test_round_trip_every_form), formats/sabotage/h5w_gather_row.patch
(test_gzip_round_trip), formats/sabotage/h5ad_categorize_codes.patch (test_convert_strings),
formats/sabotage/h5ad_densify_sum.patch (test_as_dense)."""
from std.testing import TestSuite
from std.os import getenv, remove
from std.ffi import external_call
from checks.native_tests.testsuite_cases import require as _require
from core.fn_entry_kit import FN_I32, FN_I64, FN_F64, FN_F32, FN_U8, FN_TEXT
from core.member_dtypes import MEMBER_BOOL, MEMBER_I8, MEMBER_F32 as _MF32, MEMBER_F64 as _MF64
from core.result_store import ResultArray
from formats.hdf5_file import h5_open
from formats.h5ad_read import H5adRead, h5ad_element
from formats.hdf5_write import h5w_type, h5w_space, H5W_TEXT
from formats.h5ad_write import H5adWriteOptions, h5ad_write_state, h5ad_compression_level, h5ad_as_dense
from formats.single_cell_data import (
    ScdState, ScdElement, scd_from_h5ad, scd_owned, SCD_SLOT_X, SCD_SLOT_OBS, SCD_SLOT_OBSM, SCD_ARRAY,
    SCD_STRING_ARRAY,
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


def _text_bytes(values: List[String]) -> List[UInt8]:
    var data = List[UInt8]()
    for i in range(len(values)):  # small-loop(a fixture's few values)
        var b = values[i].as_bytes()
        for k in range(len(b)):  # small-loop(one value's bytes)
            data.append(b[k])
        data.append(UInt8(0))
    return data^


def _text(name: String, values: List[String]) -> ResultArray:
    return ResultArray(name.copy(), FN_TEXT, 1, len(values), 0, _text_bytes(values))


struct _Source(Movable):
    """Elements in read_h5ad's form: each element's fields are the ones added after it (`starts`)."""
    var keys: List[String]
    var kinds: List[String]
    var starts: List[Int]
    var fields: List[ResultArray]

    def __init__(out self):
        self.keys = List[String]()
        self.kinds = List[String]()
        self.starts = List[Int]()
        self.fields = List[ResultArray]()

    def element(mut self, key: String, kind: String):
        self.keys.append(key.copy())
        self.kinds.append(kind.copy())
        self.starts.append(len(self.fields))

    def field(mut self, var f: ResultArray):
        self.fields.append(f^)


def _read_form(var s: _Source) -> H5adRead:
    """`s` as the read read_h5ad makes (formats/h5ad_read.mojo H5adRead: each element, then its fields), its fields
    moved in."""
    var r = H5adRead()
    var n = len(s.keys)
    var f = 0
    for i in range(n):  # small-loop(the fixture's elements)
        r.element(s.keys[i].copy(), s.kinds[i].copy())
        var end = s.starts[i + 1] if i + 1 < n else len(s.fields)
        while f < end:  # small-loop(one element's fields)
            var x = ResultArray(String(""), FN_I64, 1, 0, 0, List[UInt8]())
            swap(x, s.fields[f])
            var which = r.r.named(x.name.copy(), x.dtype)
            r.r.fields.append(x^)
            r.r.taken[which] = True
            f += 1
    return r^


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


def _write(var s: _Source, path: String, options: H5adWriteOptions) raises:
    """`s` made a container by lane w630's scd_from_h5ad (its fields moved in) and written by h5ad_write_state, the
    body the C entry write_h5ad calls."""
    var state = scd_from_h5ad(_read_form(s^))
    h5ad_write_state(path, state, options)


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
    """Field b (read back) equals field a (written): dtype (a bool is read back bool, and so is a mask written from
    uint8 0 / 1: the writer writes every mask as h5py's bool), rank, extents and every byte."""
    var want = MEMBER_BOOL if (a.dtype == MEMBER_BOOL or (a.dtype == FN_U8 and a.name.endswith(".mask"))) else a.dtype
    _require(b.dtype == want, what + ": dtype " + String(b.dtype) + ", written " + String(a.dtype))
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


def _keep(suffix: String) -> String:
    """The offline check's copy of a file (tools/oracle/oracle_h5ad.py), "" when MOJOLEARN_H5AD_KEEP is not set."""
    var keep = getenv("MOJOLEARN_H5AD_KEEP", "")
    if keep.byte_length() == 0:
        return String("")
    return keep + suffix


def test_round_trip_every_form() raises:
    """THE FIXTURE written with compression None and convert_strings_to_categoricals (its string columns are
    distinct: nothing converted), read back by our reader: every element and field equal, bit for bit. Exactly the
    fixture's elements come back (no element added or lost): AnnData's encodings are read back as the same kinds."""
    var path = _base("roundtrip.h5ad")
    _write(_fixture(), path, H5adWriteOptions())
    var back = _read(path)
    var want = _fixture()
    _require(len(back.keys) == len(want.keys), "elements read back " + String(len(back.keys)) + ", written "
        + String(len(want.keys)))
    _round_trip(want, back)
    _drop(path)
    var keep = _keep(".h5ad")
    if keep.byte_length() > 0:
        _write(_fixture(), keep, H5adWriteOptions())


# beside the other AnnData-written files (lane w855: it named src/checks/native_tests/fixtures/h5ad/, a directory
# .gitignore leaves out because its siblings are unpacked from their packs, so the file could never be committed)
comptime ANNDATA_FIXTURE = "tests/native/fixtures/h5ad/anndata_written.h5ad"


def _narrowed(a: ResultArray, dtype: Int, item: Int) -> ResultArray:
    """The int64 field `a` (small values, none negative) in the narrower integer word `dtype` of `item` bytes: the low
    bytes of each little-endian word."""
    var data = List[UInt8](capacity=item * a.rows)
    for k in range(a.rows):  # small-loop(a fixture field's values)
        for b in range(item):  # small-loop(one word's bytes)
            data.append(a.data[8 * k + b])
    return ResultArray(a.name.copy(), dtype, a.rank, a.rows, a.cols, data^)


def test_anndata_written_fixture() raises:
    """A file REAL AnnData wrote (anndata 0.14.0 through h5py: superblock 0, symbol-table groups, its own heaps and
    datatypes; written once offline by tools/oracle/oracle_h5ad.py fixture --write from THE FIXTURE's values) read by
    our reader: every element and field of THE FIXTURE is there with its kind and the same values, bit for bit (a
    bool read bool; the sparse indices and pointers int32 and the codes int8, the widths scipy and pandas chose and
    AnnData stored: the reader keeps a file's width since 4381d2b14f). AnnData writes empty dicts the fixture does not
    name (varp, raw/varm): those are extra elements, allowed. A missing file is red (AGENTS.md: never skipped)."""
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
        var what = "AnnData's " + s.fields[k].name
        if s.fields[k].name.endswith(".indices") or s.fields[k].name.endswith(".indptr"):
            _same(_narrowed(s.fields[k], FN_I32, 4), back.r.fields[j], what)
        elif s.fields[k].name.endswith(".codes"):
            _same(_narrowed(s.fields[k], MEMBER_I8, 1), back.r.fields[j], what)
        else:
            _same(s.fields[k], back.r.fields[j], what)


def _file_bytes(path: String) raises -> List[UInt8]:
    with open(path, "r") as fh:
        return fh.read_bytes()


def _expect_bytes(got: List[UInt8], want: List[Int], what: String) raises:
    _require(len(got) == len(want), what + ": " + String(len(got)) + " bytes, the specification's " + String(len(want)))
    for k in range(len(want)):  # small-loop(one message's bytes)
        _require(Int(got[k]) == want[k], what + ": byte " + String(k) + " is " + String(Int(got[k])) + ", the "
            + "specification's " + String(want[k]))


def test_datatype_bytes() raises:
    """The datatype and dataspace messages, byte for byte as the HDF5 specification lays them out (worked by hand from
    its tables; libhdf5's H5T_IEEE_F32LE / F64LE, h5py's variable-length UTF-8 string and its numpy bool), never from
    our reader: a float32 is class 1 version 1, bit field 0x20 0x1F 0x00, size 4, offset 0, precision 32, exponent at
    23 of 8 bits, mantissa at 0 of 23, bias 127; a variable-length string class 9 version 1, bit field 0x01 (a
    string, null-terminated) 0x01 (UTF-8) 0x00, size 16, its base an unsigned byte; a bool an enumeration of two
    members over a signed byte, "FALSE" / "TRUE" padded to 8; a scalar dataspace version 2 type 0, a simple one of
    extent 3 version 2 rank 1 type 1 then the 8-byte extent."""
    var f32: List[Int] = [0x11, 0x20, 0x1F, 0x00, 4, 0, 0, 0, 0, 0, 32, 0, 23, 8, 0, 23, 127, 0, 0, 0]
    _expect_bytes(h5w_type(_MF32), f32, "float32's datatype")
    var f64: List[Int] = [0x11, 0x20, 0x3F, 0x00, 8, 0, 0, 0, 0, 0, 64, 0, 52, 11, 0, 52, 0xFF, 0x03, 0, 0]
    _expect_bytes(h5w_type(_MF64), f64, "float64's datatype")
    var vlen: List[Int] = [0x19, 0x01, 0x01, 0x00, 16, 0, 0, 0, 0x10, 0x00, 0x00, 0x00, 1, 0, 0, 0, 0, 0, 8, 0]
    _expect_bytes(h5w_type(H5W_TEXT), vlen, "a variable-length UTF-8 string's datatype")
    var boolean: List[Int] = [0x18, 2, 0, 0, 1, 0, 0, 0, 0x10, 0x08, 0, 0, 1, 0, 0, 0, 0, 0, 8, 0,
                              70, 65, 76, 83, 69, 0, 0, 0, 84, 82, 85, 69, 0, 0, 0, 0, 0, 1]
    _expect_bytes(h5w_type(MEMBER_BOOL), boolean, "h5py's bool")
    var none = List[Int]()
    var scalar: List[Int] = [2, 0, 0, 0]
    _expect_bytes(h5w_space(none, True), scalar, "a scalar dataspace")
    var dims: List[Int] = [3]
    var simple: List[Int] = [2, 1, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0]
    _expect_bytes(h5w_space(dims, False), simple, "a simple dataspace of extent 3")


def test_bytes_deterministic() raises:
    """The same container written twice gives the same bytes (no time, a fixed layout), and the superblock says what
    the file is (bytes worked from the specification's version 2 superblock): signature, version 2, 8-byte offsets
    and lengths, flags 0, base 0, no extension (every bit set), its end of file address the file's length, the root
    group's header an "OHDR" version 2 with flags 0x02 (no times stored)."""
    var a_path = _base("det-a.h5ad")
    var b_path = _base("det-b.h5ad")
    _write(_fixture(), a_path, H5adWriteOptions())
    _write(_fixture(), b_path, H5adWriteOptions())
    var a = _file_bytes(a_path)
    var b = _file_bytes(b_path)
    _require(len(a) == len(b), "two writes: " + String(len(a)) + " and " + String(len(b)) + " bytes")
    for k in range(len(a)):  # small-loop(the fixture file's bytes: a few kilobytes)
        if a[k] != b[k]:
            _require(False, "two writes differ at byte " + String(k))
    var sig: List[Int] = [0x89, 0x48, 0x44, 0x46, 0x0D, 0x0A, 0x1A, 0x0A]
    for k in range(8):  # small-loop(the signature)
        _require(Int(a[k]) == sig[k], "the HDF5 signature")
    _require(Int(a[8]) == 2 and Int(a[9]) == 8 and Int(a[10]) == 8 and Int(a[11]) == 0,
             "superblock version 2, offsets and lengths of 8, flags 0")
    for k in range(8):  # small-loop(the base address and the extension's)
        _require(Int(a[12 + k]) == 0, "base address 0")
        _require(Int(a[20 + k]) == 255, "no superblock extension (the undefined address)")
    var eof = 0
    var root = 0
    for k in range(8):  # small-loop(two address words)
        eof |= Int(a[28 + k]) << (8 * k)
        root |= Int(a[36 + k]) << (8 * k)
    _require(eof == len(a), "end of file address " + String(eof) + ", the file " + String(len(a)) + " bytes")
    _require(Int(a[root]) == ord("O") and Int(a[root + 1]) == ord("H") and Int(a[root + 2]) == ord("D")
             and Int(a[root + 3]) == ord("R") and Int(a[root + 4]) == 2 and Int(a[root + 5]) == 0x02,
             "the root's header: OHDR version 2, flags 0x02")
    _drop(a_path)
    _drop(b_path)


def _many(n: Int) -> _Source:
    """X float64 (n, 1) = 0.5 k, and obs's index of n names "k<k>". At n = 140000: three global heap collections
    (65535 objects each); the index's records (2.24 MB) chunked by h5py's guess into 128 chunks of 1094 (more than
    the 64 of a node: a two-level chunk B-tree, its leaves linked by their siblings), X into 64 of 2188."""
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
    _write(_fixture(), path, options)
    _round_trip(_fixture(), _read(path))
    _drop(path)
    var big_path = _base("gzip-big.h5ad")
    _write(_many(140000), big_path, options)
    _round_trip(_many(140000), _read(big_path))
    var plain = _base("plain-big.h5ad")
    _write(_many(140000), plain, H5adWriteOptions())
    _round_trip(_many(140000), _read(plain))
    _drop(big_path)
    _drop(plain)
    var keep = _keep(".gzip.h5ad")
    if keep.byte_length() > 0:
        _write(_fixture(), keep, options)
        _write(_many(140000), _keep(".big-gzip.h5ad"), options)


def test_lzf_round_trip() raises:
    """THE FIXTURE (its small arrays do not shrink: chunks stored as they are, the filter's bit set in their masks) and a
    container of 3000 rows (X and the index's records in chunks that do) written with compression='lzf', read back equal,
    bit for bit."""
    var options = H5adWriteOptions()
    options.level = h5ad_compression_level(String("lzf"), True, 0, False)
    var path = _base("lzf.h5ad")
    _write(_fixture(), path, options)
    _round_trip(_fixture(), _read(path))
    _write(_many(3000), path, options)
    _round_trip(_many(3000), _read(path))
    _drop(path)


def test_convert_strings() raises:
    """convert_strings_to_categoricals (AnnData's default): obs's string column ["T", "B", "T"] is written as a
    categorical, categories ["B", "T"] (sorted), codes [1, 0, 1] (int8, pandas' width for two
    categories, in the file and as read), not ordered; ["x", "y", "z"] (all distinct) stays a string-array; with the
    option off both stay strings."""
    var path = _base("convert.h5ad")
    _write(_strings(), path, H5adWriteOptions())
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
    _require(codes.dtype == MEMBER_I8 and codes.rows == 3 and codes.data[0] == 1 and codes.data[1] == 0
             and codes.data[2] == 1, "codes [1, 0, 1] int8")
    ref cats = back.r.fields[_find(back.r.fields, "obs/kind.categories")]
    var want: List[UInt8] = [66, 0, 84, 0]
    _require(cats.dtype == FN_TEXT and cats.rows == 2 and len(cats.data) == 4, "two categories")
    for k in range(4):  # small-loop(the categories' bytes)
        _require(cats.data[k] == want[k], "categories ['B', 'T']")
    ref ordered = back.r.fields[_find(back.r.fields, "obs/kind.ordered")]
    _require(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(ordered.data.unsafe_ptr()))[0] == 0,
             "not ordered")
    _ = len(back.keys)  # (lane w686a) read through an address above: named again past the read (AGENTS.md part 6)
    var off = H5adWriteOptions()
    off.convert = False
    var off_path = _base("convert-off.h5ad")
    _write(_strings(), off_path, off)
    _round_trip(_strings(), _read(off_path))
    _drop(path)
    _drop(off_path)


def _strings() -> _Source:
    var s = _Source()
    s.element("obs", "dataframe")
    s.field(_text("obs.index", [String("c0"), String("c1"), String("c2")]))
    s.field(_text("obs.columns", [String("kind"), String("tag")]))
    s.element("obs/kind", "string-array")
    s.field(_text("obs/kind", [String("T"), String("B"), String("T")]))
    s.element("obs/tag", "string-array")
    s.field(_text("obs/tag", [String("x"), String("y"), String("z")]))
    return s^


def _csr() -> _Source:
    var s = _Source()
    s.element("X", "csr_matrix")
    s.field(_num("X.data", FN_F32, 1, 4, 0, [1.0, 2.0, 3.0, 4.0]))
    s.field(_num("X.indices", FN_I32, 1, 4, 0, [0.0, 2.0, 2.0, 1.0]))
    s.field(_num("X.indptr", FN_I64, 1, 3, 0, [0.0, 3.0, 4.0]))
    s.field(_num("X.shape", FN_I64, 1, 2, 0, [2.0, 3.0]))
    return s^


def _csc() -> _Source:
    var c = _Source()
    c.element("X", "csc_matrix")
    c.field(_num("X.data", FN_F32, 1, 4, 0, [1.0, 4.0, 2.0, 3.0]))
    c.field(_num("X.indices", FN_I64, 1, 4, 0, [0.0, 1.0, 0.0, 0.0]))
    c.field(_num("X.indptr", FN_I64, 1, 4, 0, [0.0, 1.0, 2.0, 4.0]))
    c.field(_num("X.shape", FN_I64, 1, 2, 0, [2.0, 3.0]))
    return c^


def test_as_dense() raises:
    """as_dense=['X'] of a CSR (2, 3) with data [1, 2, 3, 4], indices [0, 2, 2, 1] (int32), indptr [0, 3, 4] (row 0
    holds column 2 twice): the dense array scipy's toarray gives, duplicates summed: [[1, 0, 5], [0, 4, 0]] float32;
    the CSC of the same entries (indptr over columns [0, 1, 2, 4], indices [0, 1, 0, 0], int64) the same array. X is
    the only element written besides obs and var (AnnData writes both always; their default names "0", "1" and "0",
    "1", "2", from X's shape)."""
    var options = H5adWriteOptions()
    var names: List[String] = [String("X")]
    options.as_dense = h5ad_as_dense(names)
    var want: List[Float32] = [1.0, 0.0, 5.0, 0.0, 4.0, 0.0]
    for which in range(2):  # small-loop(the CSR and the CSC form)
        var path = _base("dense-" + String(which) + ".h5ad")
        if which == 0:
            _write(_csr(), path, options)
        else:
            _write(_csc(), path, options)
        var back = _read(path)
        var x_at = -1
        for j in range(len(back.keys)):  # small-loop(the elements read back)
            if back.keys[j] == "X":
                x_at = j
        _require(x_at >= 0 and back.kinds[x_at] == "array", "X written dense: an array")
        ref x = back.r.fields[_find(back.r.fields, "X")]
        _require(x.dtype == FN_F32 and x.rank == 2 and x.rows == 2 and x.cols == 3, "X float32 (2, 3)")
        var xp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(x.data.unsafe_ptr()))
        for k in range(6):  # small-loop(the dense values)
            _require(xp[k] == want[k], "X[" + String(k) + "] " + String(xp[k]) + ", want " + String(want[k]))
        ref var_index = back.r.fields[_find(back.r.fields, "var.index")]
        var names_want: List[UInt8] = [48, 0, 49, 0, 50, 0]
        _require(var_index.rows == 3 and len(var_index.data) == 6, "var's default names: three")
        for k in range(6):  # small-loop(the names' bytes)
            _require(var_index.data[k] == names_want[k], "var's default names '0', '1', '2'")
        _drop(path)


def test_container_forms() raises:
    """Forms only a container (not a file read) holds, built by hand as lane w630's set builds them: obs's column
    'kind' BORROWED in Arrow's form (bytes "TBT", int32 offsets [0, 1, 2, 3]) and obs with NO index set (n_obs 3):
    written, obs's index is AnnData's default names '0', '1', '2' (bytes 48 0 49 0 50 0), 'kind' a categorical of
    codes [1, 0, 1] over ['B', 'T'] (its places taken from the offsets, no scan of the bytes); var, with nothing set,
    an empty frame. Refused in AnnData's words: an X of three dimensions, a key with a forward slash in obsm."""
    var bytes: List[UInt8] = [84, 66, 84]
    var offsets: List[Int32] = [0, 1, 2, 3]
    var s = ScdState()
    s.n_obs = 3
    var col = ScdElement(SCD_SLOT_OBS, String("kind"), SCD_STRING_ARRAY)
    col.data.field = ResultArray(String(""), FN_TEXT, 1, 3, 0, List[UInt8]())
    col.data.lent = Int(bytes.unsafe_ptr())
    col.data.nbytes = 3
    col.data.offsets = Int(offsets.unsafe_ptr())
    col.data.wide = False
    col.data.present = True
    var shape: List[Int] = [3]
    col.shape = shape^
    s.elements.append(col^)
    var path = _base("container.h5ad")
    h5ad_write_state(path, s, H5adWriteOptions())
    _ = bytes.unsafe_ptr()
    _ = offsets.unsafe_ptr()
    var back = _read(path)
    ref index = back.r.fields[_find(back.r.fields, "obs.index")]
    var names_want: List[UInt8] = [48, 0, 49, 0, 50, 0]
    _require(index.rows == 3 and len(index.data) == 6, "obs's default names: three")
    for k in range(6):  # small-loop(the names' bytes)
        _require(index.data[k] == names_want[k], "obs's default names '0', '1', '2'")
    ref codes = back.r.fields[_find(back.r.fields, "obs/kind.codes")]
    _require(codes.dtype == MEMBER_I8 and codes.rows == 3 and codes.data[0] == 1 and codes.data[1] == 0
             and codes.data[2] == 1, "the Arrow column's codes [1, 0, 1] int8")
    ref cats = back.r.fields[_find(back.r.fields, "obs/kind.categories")]
    var cats_want: List[UInt8] = [66, 0, 84, 0]
    _require(len(cats.data) == 4, "two categories")
    for k in range(4):  # small-loop(the categories' bytes)
        _require(cats.data[k] == cats_want[k], "categories ['B', 'T']")
    ref var_index = back.r.fields[_find(back.r.fields, "var.index")]
    _require(var_index.rows == 0, "var written empty")
    _drop(path)
    # X of three dimensions (anndata/_core/storage.py _non_2d_message)
    var t = ScdState()
    var x = ScdElement(SCD_SLOT_X, String(""), SCD_ARRAY)
    var cube = ResultArray(String(""), FN_F32, 3, 2, 4, _words(FN_F32, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
    var extents: List[Int] = [2, 2, 2]
    cube.shape = extents^
    x.data = scd_owned(cube^)
    t.elements.append(x^)
    var text = String("")
    try:
        h5ad_write_state(_base("cube.h5ad"), t, H5adWriteOptions())
    except error:
        text = String(error)
    _require(text == "ValueError: X must be 2-dimensional, but got an array with shape (2, 2, 2) (ndim=3). Storing "
             + "higher-dimensional arrays in `X` or `layers` violates the AnnData specification, and cannot be written "
             + "to disk.", "X of three dimensions: " + text)
    # a forward slash in an obsm key (anndata/_io/utils.py _check_has_no_slash_key)
    var u = ScdState()
    var m = ScdElement(SCD_SLOT_OBSM, String("a/b"), SCD_ARRAY)
    m.data = scd_owned(_num("", FN_F64, 2, 1, 1, [1.0]))
    u.elements.append(m^)
    text = String("")
    try:
        h5ad_write_state(_base("slash.h5ad"), u, H5adWriteOptions())
    except error:
        text = String(error)
    _require(text == "ValueError: Forward slashes are not allowed in keys in obsm", "slash key: " + text)
    _drop(_base("cube.h5ad"))
    _drop(_base("slash.h5ad"))


def test_refusals() raises:
    """The options refused in h5py's and AnnData's words: compression 'lzf' with compression_opts, an unknown filter,
    compression_opts alone, a gzip level of 10, as_dense of 'obsm/X_pca'; 'raw.X' read as 'raw/X'."""
    var texts = List[String]()
    try:
        _ = h5ad_compression_level(String("lzf"), True, 4, True)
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
    _require(texts[0] == "ValueError: LZF compression filter accepts no options", "lzf with options: " + texts[0])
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
