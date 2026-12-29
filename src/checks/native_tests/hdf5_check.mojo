# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane hdf5 (core/hdf5_file.mojo, core/hdf5_heap.mojo, core/hdf5_read.mojo, core/hdf5_data.mojo,
core/netcdf_read.mojo, medimg/formats_minc.mojo, core/h5ad_read.mojo): tiny HDF5 and NetCDF files are built here as
byte lists, field by field, from the layouts of the HDF5 File Format Specification 3.0 and the NetCDF Classic Format
Specification (the builders below name each field), written to disk and read back through the core readers.

Every expectation follows from the bytes written: a contiguous dataset's elements are its bytes in C order (a
big-endian float64 its words reversed); a chunked dataset's element (r, c) comes from chunk (r // 2, c // 2) at
(r % 2, c % 2), each chunk shuffled (byte b of element i at b * n + i) then deflated by zlib, a chunk the B-tree leaves
out holding the fill value; a variable-length string is its global heap object's bytes; MINC's normalised value is
clip(raw, valid_range) * (imax - imin) / (vmax - vmin) + imin - vmin * slope for the slice's image-max / image-min,
its affine nibabel's (the spatial dimensions' default cosines times their steps, the cosines times the starts);
an .h5ad file's elements are named and kinded by their encoding-type attributes.

Light fixtures (a 2 x 3 and a 5 x 3 dataset, a 2 x 2 x 2 volume, an AnnData file of 3 cells and 2 genes); each test a
few calls. The fault arms (tools/identity_lanes/native_faults.checks): core/sabotage/hdf5_superblock_root.patch
(test_superblock0_contiguous), hdf5_btree_offset.patch (test_chunked_deflate_shuffle), hdf5_unshuffle.patch
(test_chunked_deflate_shuffle), hdf5_gheap_offset.patch (test_superblock2_vlen_attrs, test_h5ad_read),
formats/sabotage/w855_h5ad_index_mask.patch (test_h5ad_str_index),
medimg/sabotage/minc_slope.patch (test_minc2_volume, test_minc1_volume)."""
from std.testing import TestSuite
from std.os import getenv, remove
from std.ffi import external_call
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require as _require
from formats.formats_io import mi_write_file, mi_deflate
from formats.formats_load import mi_open_volume
from core.fn_entry_kit import FN_I32, FN_I64, FN_F64, FN_F32, FN_U8, FN_TEXT
from core.member_dtypes import MEMBER_I8
from formats.hdf5_file import H5File, H5_UNDEF, h5_open, h5_lookup3
from formats.hdf5_read import h5_path, h5_object, h5_attributes, h5_find_attr, h5_links, h5_root, H5I_FIXED_ARRAY
from formats.hdf5_data import H5Data, h5_read_data, h5_numbers_into, h5_text_bytes, h5_attr_data, h5_f64_values, h5_texts
from formats.h5ad_read import H5adRead, h5ad_element
from formats.h5ad_entry import _keys as h5ad_entry_keys  # read_h5ad's keys reader (one str is a list of one)
from core.result_store import ResultArray, result_at, result_release
from core.function_call import FunctionView
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT
from checks.native_tests.function_plan_kit import routed_plan, function_table, plan_run
from formats.function_rows_h5ad import fn_h5ad_route
# lane w630 (task L7): read_h5ad answers the native container (formats/single_cell_data.mojo)
from formats.h5ad_read import h5ad_read
from formats.single_cell_data import (
    SCD_FAMILY, SCD_SLOT_X, SCD_SLOT_OBS, SCD_SLOT_VAR, SCD_SLOT_UNS, ScdState, scd_from_h5ad, scd_state_of,
    scd_element_names, scd_kind_word, scd_keys, scd_describe, _find, _read_out,
)
from core.member_state_entry import member_state_at
from core.member_state_ops import member_state_free

comptime _UNDEF = -1


def _base(name: String) -> String:
    return (getenv("TMPDIR", "/tmp") + "/mojolearn-check-hdf5-" + String(Int(external_call["getpid", Int32]()))
            + "-" + name)


def _drop(path: String):
    try:
        remove(path)
    except:
        pass


# ---- the byte builder


struct _W(Movable):
    """Bytes appended field by field (little-endian words unless named otherwise)."""
    var b: List[UInt8]

    def __init__(out self):
        self.b = List[UInt8]()

    def at(self) -> Int:
        return len(self.b)

    def u8(mut self, v: Int):
        self.b.append(UInt8(v & 255))

    def le(mut self, v: Int, n: Int):
        for k in range(n):  # small-loop(one word's bytes)
            self.b.append(UInt8((v >> (8 * k)) & 255))

    def be(mut self, v: Int, n: Int):
        for k in range(n - 1, -1, -1):  # small-loop(one word's bytes)
            self.b.append(UInt8((v >> (8 * k)) & 255))

    def zeros(mut self, n: Int):
        for _ in range(n):  # small-loop(a reserved or scratch field)
            self.b.append(UInt8(0))

    def undef(mut self):
        for _ in range(8):  # small-loop(the undefined address)
            self.b.append(UInt8(255))

    def text(mut self, s: String):
        var bytes = s.as_bytes()
        for k in range(len(bytes)):  # small-loop(one text's bytes)
            self.b.append(bytes[k])

    def raw(mut self, data: List[UInt8]):
        for k in range(len(data)):  # small-loop(a few bytes)
            self.b.append(data[k])

    def pad8(mut self):
        while len(self.b) % 8 != 0:  # small-loop(at most 7 bytes)
            self.b.append(UInt8(0))

    def put(mut self, at: Int, v: Int, n: Int):
        for k in range(n):  # small-loop(one word's bytes)
            self.b[at + k] = UInt8((v >> (8 * k)) & 255)

    def f64(mut self, v: Float64):
        self.le(Int(bitcast[DType.uint64](v)), 8)

    def f64_be(mut self, v: Float64):
        self.be(Int(bitcast[DType.uint64](v)), 8)


def _bytes(var w: _W) -> List[UInt8]:
    var out = List[UInt8]()
    swap(out, w.b)  # an owned field leaves its aggregate by swap (AGENTS part 6)
    return out^


def _d1(a: Int) -> List[Int]:
    var out: List[Int] = [a]
    return out^


def _d2(a: Int, b: Int) -> List[Int]:
    var out: List[Int] = [a, b]
    return out^


def _d3(a: Int, b: Int, c: Int) -> List[Int]:
    var out: List[Int] = [a, b, c]
    return out^


def _s2(a: String, b: String) -> List[String]:
    var out: List[String] = [a.copy(), b.copy()]
    return out^


def _s3(a: String, b: String, c: String) -> List[String]:
    var out: List[String] = [a.copy(), b.copy(), c.copy()]
    return out^


# ---- HDF5 message bodies (specification section IV.A.2)


def _space(dims: List[Int]) -> List[UInt8]:
    """A dataspace message version 2: simple (type 1) with the dims, scalar (type 0) with none."""
    var w = _W()
    w.u8(2)
    w.u8(len(dims))
    w.u8(0)
    w.u8(1 if len(dims) > 0 else 0)
    for k in range(len(dims)):  # small-loop(the dims)
        w.le(dims[k], 8)
    return _bytes(w^)


def _space1(dims: List[Int]) -> List[UInt8]:
    """A dataspace message version 1 (8 bytes, then the dims)."""
    var w = _W()
    w.u8(1)
    w.u8(len(dims))
    w.le(0, 6)
    for k in range(len(dims)):  # small-loop(the dims)
        w.le(dims[k], 8)
    return _bytes(w^)


def _t_int(size: Int, signed: Bool) -> List[UInt8]:
    """A fixed-point datatype version 1, little-endian: class 0, bit 3 signed; bit offset 0, full precision."""
    var w = _W()
    w.u8(0x10)
    w.u8(0x08 if signed else 0)
    w.u8(0)
    w.u8(0)
    w.le(size, 4)
    w.le(0, 2)
    w.le(8 * size, 2)
    return _bytes(w^)


def _t_float(size: Int, big: Bool) -> List[UInt8]:
    """An IEEE floating-point datatype version 1: class 1; byte order bit 0, mantissa normalisation 2 (bits 4-5),
    the sign at bit 31 / 63; offset 0, precision, exponent location / size, mantissa location / size, bias."""
    var w = _W()
    w.u8(0x11)
    w.u8(0x20 | (1 if big else 0))
    w.u8(31 if size == 4 else 63)
    w.u8(0)
    w.le(size, 4)
    w.le(0, 2)
    w.le(8 * size, 2)
    w.u8(23 if size == 4 else 52)
    w.u8(8 if size == 4 else 11)
    w.u8(0)
    w.u8(23 if size == 4 else 52)
    w.le(127 if size == 4 else 1023, 4)
    return _bytes(w^)


def _t_str(size: Int) -> List[UInt8]:
    """A fixed-length string datatype: class 3, null-padded (1), ASCII."""
    var w = _W()
    w.u8(0x13)
    w.u8(1)
    w.u8(0)
    w.u8(0)
    w.le(size, 4)
    return _bytes(w^)


def _t_vstr() -> List[UInt8]:
    """h5py's variable-length string: class 9, type 1 (string), UTF-8 (bits 8-11 = 1); 16-byte elements; the base a
    1-byte string."""
    var w = _W()
    w.u8(0x19)
    w.u8(0x01)
    w.u8(0x01)
    w.u8(0)
    w.le(16, 4)
    w.raw(_t_str(1))
    return _bytes(w^)


def _t_bool() -> List[UInt8]:
    """h5py's bool: an enumeration version 1 (class 8, two members) over int8, names padded to 8, values 0, 1."""
    var w = _W()
    w.u8(0x18)
    w.u8(2)
    w.u8(0)
    w.u8(0)
    w.le(1, 4)
    w.raw(_t_int(1, True))
    w.text("FALSE")
    w.le(0, 3)
    w.text("TRUE")
    w.le(0, 4)
    w.u8(0)
    w.u8(1)
    return _bytes(w^)


def _compact(data: List[UInt8]) -> List[UInt8]:
    """A data layout message version 3, compact: the size, then the data."""
    var w = _W()
    w.u8(3)
    w.u8(0)
    w.le(len(data), 2)
    w.raw(data)
    return _bytes(w^)


def _contiguous(address: Int, size: Int) -> List[UInt8]:
    var w = _W()
    w.u8(3)
    w.u8(1)
    w.le(address, 8)
    w.le(size, 8)
    return _bytes(w^)


def _link(name: String, address: Int) -> List[UInt8]:
    """A link message version 1: flags 0 (a hard link, the name's length in one byte)."""
    var w = _W()
    w.u8(1)
    w.u8(0)
    w.u8(name.byte_length())
    w.text(name)
    w.le(address, 8)
    return _bytes(w^)


def _attr(name: String, dtype: List[UInt8], space: List[UInt8], data: List[UInt8]) -> List[UInt8]:
    """An attribute message version 3: flags 0, the name (with its NUL), datatype and dataspace sizes, charset, then
    each part unpadded."""
    var w = _W()
    w.u8(3)
    w.u8(0)
    w.le(name.byte_length() + 1, 2)
    w.le(len(dtype), 2)
    w.le(len(space), 2)
    w.u8(0)
    w.text(name)
    w.u8(0)
    w.raw(dtype)
    w.raw(space)
    w.raw(data)
    return _bytes(w^)


def _seal(mut w: _W, start: Int, count: Int):
    """The metadata checksum (lookup3, core/hdf5_file.mojo h5_lookup3) of bytes [start, start + count), written into
    the four bytes at start + count (already appended as zeros). The reader verifies every one (audit-dist)."""
    var s = Int(h5_lookup3(Int(w.b.unsafe_ptr()) + start, count))
    w.put(start + count, s, 4)


def _ohdr(mut w: _W, kinds: List[Int], bodies: List[List[UInt8]]) -> Int:
    """An object header version 2 ("OHDR", flags 2: chunk 0's size in 4 bytes; 4-byte message headers), sealed with
    its checksum; its address."""
    var at = w.at()
    var size = 0
    for k in range(len(bodies)):  # small-loop(the messages)
        size += 4 + len(bodies[k])
    w.text("OHDR")
    w.u8(2)
    w.u8(2)
    w.le(size, 4)
    for k in range(len(bodies)):  # small-loop(the messages)
        w.u8(kinds[k])
        w.le(len(bodies[k]), 2)
        w.u8(0)
        w.raw(bodies[k])
    w.le(0, 4)
    _seal(w, at, w.at() - 4 - at)
    return at


def _oh1(mut w: _W, kinds: List[Int], bodies: List[List[UInt8]]) -> Int:
    """An object header version 1 (16-byte prefix; 8-byte message headers, bodies padded to 8); its address."""
    w.pad8()
    var at = w.at()
    var size = 0
    for k in range(len(bodies)):  # small-loop(the messages)
        size += 8 + (len(bodies[k]) + 7) // 8 * 8
    w.u8(1)
    w.u8(0)
    w.le(len(bodies), 2)
    w.le(1, 4)
    w.le(size, 4)
    w.le(0, 4)
    for k in range(len(bodies)):  # small-loop(the messages)
        w.le(kinds[k], 2)
        w.le((len(bodies[k]) + 7) // 8 * 8, 2)
        w.u8(0)
        w.le(0, 3)
        w.raw(bodies[k])
        w.pad8()
    return at


def _superblock2(mut w: _W) -> Int:
    """A version 2 superblock (sizes 8 / 8, base 0, no extension); the byte of its root address word. The caller
    writes the root's address there, then seals it: `_seal(w, 0, 44)`."""
    w.u8(0x89)
    w.text("HDF")
    w.u8(0x0D)
    w.u8(0x0A)
    w.u8(0x1A)
    w.u8(0x0A)
    w.u8(2)
    w.u8(8)
    w.u8(8)
    w.u8(0)
    w.le(0, 8)
    w.undef()
    w.le(0, 8)
    var root = w.at()
    w.le(0, 8)
    w.le(0, 4)
    return root


def _gcol(mut w: _W, objects: List[List[UInt8]]) -> Int:
    """A global heap collection ("GCOL" version 1, its size, then objects 1 .. n: index, reference count, reserved,
    size, data padded to 8); its address."""
    w.pad8()
    var at = w.at()
    w.text("GCOL")
    w.u8(1)
    w.le(0, 3)
    var size_at = w.at()
    w.le(0, 8)
    for k in range(len(objects)):  # small-loop(the objects)
        w.le(k + 1, 2)
        w.le(1, 2)
        w.le(0, 4)
        w.le(len(objects[k]), 8)
        w.raw(objects[k])
        w.pad8()
    w.put(size_at, w.at() - at, 8)
    return at


def _vlen(collection: Int, texts: List[String], first: Int) -> List[UInt8]:
    """Variable-length string elements: length, collection address, object index (first, first + 1, ...)."""
    var w = _W()
    for k in range(len(texts)):  # small-loop(the elements)
        w.le(texts[k].byte_length(), 4)
        w.le(collection, 8)
        w.le(first + k, 4)
    return _bytes(w^)


def _text_objects(texts: List[String]) -> List[List[UInt8]]:
    var out = List[List[UInt8]]()
    for k in range(len(texts)):  # small-loop(the texts)
        var w = _W()
        w.text(texts[k])
        out.append(_bytes(w^))
    return out^


def _one(v: List[UInt8]) -> List[List[UInt8]]:
    var out = List[List[UInt8]]()
    out.append(v.copy())
    return out^


# ---- superblock version 0, symbol-table groups (specification II.A, III.A.1, III.B, III.D)


def _group_v1(mut w: _W, names: List[String], addrs: List[Int]) -> Int:
    """An old-style group: its local heap (names NUL-ended from offset 8), one B-tree node (type 0, level 0, one
    child), one symbol table node with the entries in name order, and its object header (the symbol table message).
    `names` sorted. Its object header's address."""
    w.pad8()
    var segment = _W()
    segment.le(0, 8)
    var offsets = List[Int]()
    for k in range(len(names)):  # small-loop(the names)
        offsets.append(segment.at())
        segment.text(names[k])
        segment.u8(0)
        segment.pad8()
    var heap = w.at()
    w.text("HEAP")
    w.u8(0)
    w.le(0, 3)
    w.le(segment.at(), 8)
    w.undef()
    w.le(heap + 32, 8)
    w.raw(segment.b)
    w.pad8()
    var snod = w.at()
    w.text("SNOD")
    w.u8(1)
    w.u8(0)
    w.le(len(names), 2)
    for k in range(len(names)):  # small-loop(the entries)
        w.le(offsets[k], 8)
        w.le(addrs[k], 8)
        w.le(0, 4)
        w.le(0, 4)
        w.zeros(16)
    var tree = w.at()
    w.text("TREE")
    w.u8(0)
    w.u8(0)
    w.le(1, 2)
    w.undef()
    w.undef()
    w.le(0, 8)
    w.le(snod, 8)
    w.le(offsets[len(offsets) - 1] if len(offsets) > 0 else 0, 8)
    var body = _W()
    body.le(tree, 8)
    body.le(heap, 8)
    var kinds: List[Int] = [0x11]
    return _oh1(w, kinds, _one(body.b))


def _superblock0(mut w: _W) -> Int:
    """A version 0 superblock (sizes 8 / 8) with the root's symbol table entry; the byte of the entry (its object
    header address at + 8, its cached B-tree / heap at + 24 / + 32)."""
    w.u8(0x89)
    w.text("HDF")
    w.u8(0x0D)
    w.u8(0x0A)
    w.u8(0x1A)
    w.u8(0x0A)
    w.u8(0)
    w.u8(0)
    w.u8(0)
    w.u8(0)
    w.u8(0)
    w.u8(8)
    w.u8(8)
    w.u8(0)
    w.le(4, 2)
    w.le(16, 2)
    w.le(0, 4)
    w.le(0, 8)
    w.undef()
    w.le(0, 8)
    w.undef()
    var entry = w.at()
    w.le(0, 8)
    w.le(0, 8)
    w.le(0, 4)
    w.le(0, 4)
    w.zeros(16)
    return entry


def _dataset1(mut w: _W, dims: List[Int], dtype: List[UInt8], data: List[UInt8]) -> Int:
    """A contiguous dataset (version 1 object header: dataspace v1, datatype, layout v3 contiguous) whose data is
    written first."""
    w.pad8()
    var data_at = w.at()
    w.raw(data)
    var kinds: List[Int] = [0x01, 0x03, 0x08]
    var bodies = List[List[UInt8]]()
    bodies.append(_space1(dims))
    bodies.append(dtype.copy())
    bodies.append(_contiguous(data_at, len(data)))
    return _oh1(w, kinds, bodies)


def _i64_at(field: ResultArray, k: Int) -> Int:
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))[k])


def test_superblock0_contiguous() raises:
    """Superblock version 0, old-style groups, contiguous int16 and big-endian float64, fixed-length strings."""
    var w = _W()
    var entry = _superblock0(w)
    var a_bytes = _W()
    for v in range(1, 7):  # small-loop(six int16 values)
        a_bytes.le(v, 2)
    var a = _dataset1(w, _d2(2, 3),_t_int(2, True), a_bytes.b)
    var b_bytes = _W()
    b_bytes.f64_be(1.5)
    b_bytes.f64_be(-2.0)
    b_bytes.f64_be(3.25)
    var b = _dataset1(w, _d1(3),_t_float(8, True), b_bytes.b)
    var s_bytes = _W()
    s_bytes.text("ab")
    s_bytes.le(0, 2)
    s_bytes.text("cde")
    s_bytes.u8(0)
    var s = _dataset1(w, _d1(2),_t_str(4), s_bytes.b)
    var g_names: List[String] = [String("s")]
    var g_addrs: List[Int] = [s]
    var g = _group_v1(w, g_names, g_addrs)
    var names: List[String] = [String("a"), String("b"), String("g")]
    var addrs: List[Int] = [a, b, g]
    var root = _group_v1(w, names, addrs)
    w.put(entry + 8, root, 8)
    var path = _base("sb0.h5")
    mi_write_file(path, w.b)
    var f = h5_open(path)
    _require(f.version == 0 and f.root == root, "superblock 0: the root's object header from its symbol table entry")
    var ra = h5_path(f, "a")
    _require(ra == a, "the root's B-tree / symbol node / local heap name 'a'")
    var oa = h5_object(f, ra)
    var da = h5_read_data(f, oa, "a")
    _require(da.count == 6 and len(da.dims) == 2 and da.dims[0] == 2 and da.dims[1] == 3, "a is (2, 3)")
    var ia = List[Int32](length=6, fill=0)
    h5_numbers_into(f, da, oa.type_index, 2, 0, Int(ia.unsafe_ptr()), FN_I32)
    for k in range(6):  # small-loop(six values)
        _require(ia[k] == Int32(k + 1), "a's int16 values 1 .. 6 in C order")
    var ob = h5_object(f, h5_path(f, "b"))
    var db = h5_read_data(f, ob, "b")
    var fb = h5_f64_values(f, db, ob.type_index)
    _require(fb[0] == 1.5 and fb[1] == -2.0 and fb[2] == 3.25, "b's big-endian float64 words")
    var os = h5_object(f, h5_path(f, "g/s"))
    var ds = h5_read_data(f, os, "g/s")
    var text = h5_text_bytes(f, ds, os.type_index, 4, 0)
    var want: List[UInt8] = [97, 98, 0, 99, 100, 101, 0]
    _require(len(text) == len(want), "g/s: two NUL-ended values")
    for k in range(len(want)):  # small-loop(the text bytes)
        _require(text[k] == want[k], "g/s: 'ab' and 'cde' without their padding")
    _require(h5_path(f, "g/none") == H5_UNDEF, "a missing member is H5_UNDEF")
    _drop(path)


def _shuffled(values: List[Int]) -> List[UInt8]:
    """Four int32 elements, shuffled: byte b of element i at b * 4 + i."""
    var out = List[UInt8](length=16, fill=UInt8(0))
    for i in range(4):  # small-loop(the elements)
        for b in range(4):  # small-loop(the bytes)
            out[b * 4 + i] = UInt8((values[i] >> (8 * b)) & 255)
    return out^


def test_chunked_deflate_shuffle() raises:
    """A 5 x 3 int32 dataset in 2 x 2 chunks (version 1 B-tree, shuffle then deflate; chunk (2, 1) left out: the fill
    value 7)."""
    var w = _W()
    var entry = _superblock0(w)
    var chunk_at = List[Int]()
    var chunk_size = List[Int]()
    var origins = List[Int]()
    for cr in range(3):  # small-loop(the chunk rows)
        for cc in range(2):  # small-loop(the chunk columns)
            if cr == 2 and cc == 1:
                continue
            var values = List[Int]()
            for i in range(2):  # small-loop(the chunk's rows)
                for j in range(2):  # small-loop(the chunk's columns)
                    var r = 2 * cr + i
                    var c = 2 * cc + j
                    values.append(10 * r + c if r < 5 and c < 3 else 0)
            var packed = mi_deflate(_shuffled(values), 15, 6)
            w.pad8()
            chunk_at.append(w.at())
            chunk_size.append(len(packed))
            w.raw(packed)
            origins.append(2 * cr)
            origins.append(2 * cc)
    w.pad8()
    var tree = w.at()
    var n = len(chunk_at)
    w.text("TREE")
    w.u8(1)
    w.u8(0)
    w.le(n, 2)
    w.undef()
    w.undef()
    for k in range(n):  # small-loop(the chunks: key, then child)
        w.le(chunk_size[k], 4)
        w.le(0, 4)
        w.le(origins[2 * k], 8)
        w.le(origins[2 * k + 1], 8)
        w.le(0, 8)
        w.le(chunk_at[k], 8)
    w.le(0, 4)
    w.le(0, 4)
    w.le(6, 8)
    w.le(4, 8)
    w.le(0, 8)
    var layout = _W()
    layout.u8(3)
    layout.u8(2)
    layout.u8(3)
    layout.le(tree, 8)
    layout.le(2, 4)
    layout.le(2, 4)
    layout.le(4, 4)
    var pipeline = _W()
    pipeline.u8(2)
    pipeline.u8(2)
    pipeline.le(2, 2)
    pipeline.le(1, 2)
    pipeline.le(1, 2)
    pipeline.le(4, 4)
    pipeline.le(1, 2)
    pipeline.le(0, 2)
    pipeline.le(1, 2)
    pipeline.le(6, 4)
    var fill = _W()
    fill.u8(2)
    fill.u8(2)
    fill.u8(0)
    fill.u8(1)
    fill.le(4, 4)
    fill.le(7, 4)
    var kinds: List[Int] = [0x01, 0x03, 0x05, 0x0B, 0x08]
    var bodies = List[List[UInt8]]()
    bodies.append(_space1(_d2(5, 3)))
    bodies.append(_t_int(4, True))
    bodies.append(fill.b.copy())
    bodies.append(pipeline.b.copy())
    bodies.append(layout.b.copy())
    var d_at = _oh1(w, kinds, bodies)
    var names: List[String] = [String("m")]
    var addrs: List[Int] = [d_at]
    var root = _group_v1(w, names, addrs)
    w.put(entry + 8, root, 8)
    var path = _base("chunked.h5")
    mi_write_file(path, w.b)
    var f = h5_open(path)
    var o = h5_object(f, h5_path(f, "m"))
    _require(len(o.chunk) == 2 and o.chunk[0] == 2 and o.chunk[1] == 2, "the layout's chunk dims (2, 2)")
    _require(len(o.filter_ids) == 2 and o.filter_ids[0] == 2 and o.filter_ids[1] == 1, "the pipeline: shuffle, deflate")
    var d = h5_read_data(f, o, "m")
    var got = List[Int32](length=15, fill=0)
    h5_numbers_into(f, d, o.type_index, 4, 0, Int(got.unsafe_ptr()), FN_I32)
    for r in range(5):  # small-loop(the rows)
        for c in range(3):  # small-loop(the columns)
            var want = 7 if (r == 4 and c == 2) else 10 * r + c
            _require(got[3 * r + c] == Int32(want), "element (" + String(r) + ", " + String(c) + ") is "
                + String(want) + ", got " + String(got[3 * r + c]))
    _drop(path)


def test_chunk_ratio_refused() raises:
    """SAFE INPUT (w462a, 2026-12-17): a 2 x 2 int32 dataset whose one deflated chunk is declared 16384 x 16384 (1 GiB)
    over a stream of a few bytes is refused before the output and the workers' chunk scratch are sized (deflate
    gives at most 1032 bytes a byte: formats/hdf5_data.mojo _chunked); the decode used to allocate two 1 GiB scratch
    chunks and then find the stream short ("inflates to")."""
    var w = _W()
    var entry = _superblock0(w)
    var values: List[Int] = [1, 2, 3, 4]
    var raw = _W()
    for k in range(4):  # small-loop(the values)
        raw.le(values[k], 4)
    var packed = mi_deflate(raw.b, 15, 6)
    w.pad8()
    var chunk_at = w.at()
    w.raw(packed)
    w.pad8()
    var tree = w.at()
    w.text("TREE")
    w.u8(1)
    w.u8(0)
    w.le(1, 2)
    w.undef()
    w.undef()
    w.le(len(packed), 4)
    w.le(0, 4)
    w.le(0, 8)
    w.le(0, 8)
    w.le(0, 8)
    w.le(chunk_at, 8)
    w.le(0, 4)
    w.le(0, 4)
    w.le(16384, 8)
    w.le(16384, 8)
    w.le(0, 8)
    var layout = _W()
    layout.u8(3)
    layout.u8(2)
    layout.u8(3)
    layout.le(tree, 8)
    layout.le(16384, 4)
    layout.le(16384, 4)
    layout.le(4, 4)
    var pipeline = _W()
    pipeline.u8(2)
    pipeline.u8(1)
    pipeline.le(1, 2)
    pipeline.le(0, 2)
    pipeline.le(1, 2)
    pipeline.le(6, 4)
    var kinds: List[Int] = [0x01, 0x03, 0x0B, 0x08]
    var bodies = List[List[UInt8]]()
    bodies.append(_space1(_d2(2, 2)))
    bodies.append(_t_int(4, True))
    bodies.append(pipeline.b.copy())
    bodies.append(layout.b.copy())
    var d_at = _oh1(w, kinds, bodies)
    var names: List[String] = [String("m")]
    var addrs: List[Int] = [d_at]
    var root = _group_v1(w, names, addrs)
    w.put(entry + 8, root, 8)
    var path = _base("chunk_ratio.h5")
    mi_write_file(path, w.b)
    var text = String("")
    try:
        var f = h5_open(path)
        var o = h5_object(f, h5_path(f, "m"))
        _ = h5_read_data(f, o, "m")
    except e:
        text = String(e)
    _drop(path)
    _require(text.find("chunk 0 holds " + String(len(packed)) + " bytes; a chunk is 1073741824") >= 0,
             "a 1 GiB deflated chunk over " + String(len(packed)) + " bytes was not refused before the decode: " + text)


def test_superblock2_vlen_attrs() raises:
    """Superblock version 2, object headers version 2 with link messages, variable-length strings in a global heap,
    attributes (a variable-length string, a float64 pair, a bool)."""
    var w = _W()
    var root_word = _superblock2(w)
    var texts: List[String] = [String("c0"), String("cell-1"), String("")]
    var objects = _text_objects(texts)
    var heap = _gcol(w, objects)
    var label: List[String] = [String("string-array")]
    var label_obj = _text_objects(label)
    var heap2 = _gcol(w, label_obj)
    var kinds: List[Int] = [0x01, 0x03, 0x08, 0x0C, 0x0C, 0x0C]
    var bodies = List[List[UInt8]]()
    bodies.append(_space(_d1(3)))
    bodies.append(_t_vstr())
    bodies.append(_compact(_vlen(heap, texts, 1)))
    bodies.append(_attr("encoding-type", _t_vstr(), _space(List[Int]()), _vlen(heap2, label, 1)))
    var pair = _W()
    pair.f64(0.5)
    pair.f64(-4.0)
    bodies.append(_attr("range", _t_float(8, False), _space(_d1(2)), pair.b))
    var flag: List[UInt8] = [1]
    bodies.append(_attr("ordered", _t_bool(), _space(List[Int]()), flag))
    var names_at = _ohdr(w, kinds, bodies)
    var root_kinds: List[Int] = [0x06]
    var root = _ohdr(w, root_kinds, _one(_link("names", names_at)))
    w.put(root_word, root, 8)
    _seal(w, 0, 44)
    var path = _base("sb2.h5")
    mi_write_file(path, w.b)
    var f = h5_open(path)
    _require(f.version == 2 and f.root == root, "superblock 2: the root's object header address")
    var top = h5_root(f)
    var links = h5_links(f, top)
    _require(len(links) == 1 and links[0].name == "names" and links[0].addr == names_at, "the root's link message")
    var o = h5_object(f, names_at)
    var d = h5_read_data(f, o, "names")
    var bytes = h5_text_bytes(f, d, o.type_index, 16, 0)
    var want: List[UInt8] = [99, 48, 0, 99, 101, 108, 108, 45, 49, 0, 0]
    _require(len(bytes) == len(want), "three NUL-ended values (the last empty)")
    for k in range(len(want)):  # small-loop(the text bytes)
        _require(bytes[k] == want[k], "the global heap objects 'c0', 'cell-1', ''")
    var attrs = h5_attributes(f, o)
    var e = h5_find_attr(attrs, "encoding-type")
    _require(e >= 0, "the encoding-type attribute")
    var et = h5_texts(f, h5_attr_data(f, attrs[e]), attrs[e].type_index)
    _require(len(et) == 1 and et[0] == "string-array", "a scalar variable-length string attribute")
    var r = h5_find_attr(attrs, "range")
    var rv = h5_f64_values(f, h5_attr_data(f, attrs[r]), attrs[r].type_index)
    _require(len(rv) == 2 and rv[0] == 0.5 and rv[1] == -4.0, "a float64 pair attribute")
    var b = h5_find_attr(attrs, "ordered")
    var bv = h5_f64_values(f, h5_attr_data(f, attrs[b]), attrs[b].type_index)
    _require(len(bv) == 1 and bv[0] == 1.0, "h5py's bool (an enumeration over int8): TRUE is 1")
    _drop(path)


def _strings_read(fixed: Bool, inner: Bool) raises -> List[UInt8]:
    """The TEXT bytes of a file's two strings: 'a' and a NUL that ends it, then 'bc', or, with `inner`, 'b', a NUL and 'c'.
    `fixed`: 3-byte fixed-length strings, else variable-length ones whose stored lengths count the NULs."""
    var w = _W()
    var root_word = _superblock2(w)
    var one: List[UInt8] = [97, 0]
    var two: List[UInt8] = [98, 99]
    if inner:
        two = [98, 0, 99]
    var kinds: List[Int] = [0x01, 0x03, 0x08]
    var bodies = List[List[UInt8]]()
    bodies.append(_space(_d1(2)))
    if fixed:
        bodies.append(_t_str(3))
        var cells = _W()
        cells.raw(one)
        cells.zeros(1)
        cells.raw(two)
        cells.zeros(3 - len(two))
        bodies.append(_compact(cells.b))
    else:
        var objects = List[List[UInt8]]()
        objects.append(one.copy())
        objects.append(two.copy())
        var heap = _gcol(w, objects)
        var cells = _W()
        cells.le(len(one), 4)
        cells.le(heap, 8)
        cells.le(1, 4)
        cells.le(len(two), 4)
        cells.le(heap, 8)
        cells.le(2, 4)
        bodies.append(_t_vstr())
        bodies.append(_compact(cells.b))
    var names_at = _ohdr(w, kinds, bodies)
    var root_kinds: List[Int] = [0x06]
    var root = _ohdr(w, root_kinds, _one(_link("names", names_at)))
    w.put(root_word, root, 8)
    _seal(w, 0, 44)
    var path = _base("nul.h5")
    mi_write_file(path, w.b)
    try:
        var f = h5_open(path)
        var o = h5_object(f, names_at)
        var d = h5_read_data(f, o, "names")
        return h5_text_bytes(f, d, o.type_index, f.types[o.type_index].size, 0, "names")
    finally:
        _drop(path)


def test_strings_with_a_nul() raises:
    """A string's trailing NULs are its padding, in both forms of string: 'a' NUL and 'bc' read as the two NUL-ended
    values a, bc. A NUL before the end is refused, naming the element: 'b' NUL 'c' would read as two values, so that two
    strings answered three."""
    var want: List[UInt8] = [97, 0, 98, 99, 0]
    for form in range(2):  # small-loop(fixed-length, variable-length)
        var bytes = _strings_read(form == 0, False)
        _require(len(bytes) == len(want), "a trailing NUL is padding: 5 bytes, got " + String(len(bytes)))
        for k in range(len(want)):  # small-loop(the text bytes)
            _require(bytes[k] == want[k], "the values 'a' and 'bc'")
        var said = String("")
        try:
            _ = _strings_read(form == 0, True)
        except error:
            said = String(error)
        _require(said.startswith("ValueError: ") and said.find("element 'names': string element 1 holds a NUL byte") >= 0,
                 "'b' NUL 'c' is refused by its name and place: " + said)


# ---- MINC2 (HDF5) and MINC1 (NetCDF classic): the same 2 x 2 x 2 volume


def _fixed_attr(name: String, value: String) -> List[UInt8]:
    """A scalar fixed-length string attribute (libminc's form)."""
    var w = _W()
    w.text(value)
    return _attr(name, _t_str(value.byte_length()), _space(List[Int]()), w.b)


def _f64_attr(name: String, values: List[Float64]) -> List[UInt8]:
    var w = _W()
    for k in range(len(values)):  # small-loop(the values)
        w.f64(values[k])
    var dims = List[Int]()
    if len(values) > 1:
        dims.append(len(values))
    return _attr(name, _t_float(8, False), _space(dims), w.b)


def _group2(mut w: _W, names: List[String], addrs: List[Int]) -> Int:
    var kinds = List[Int]()
    var bodies = List[List[UInt8]]()
    for k in range(len(names)):  # small-loop(the members)
        kinds.append(0x06)
        bodies.append(_link(names[k], addrs[k]))
    return _ohdr(w, kinds, bodies)


def _minc_check(path: String) raises:
    """The normalised volume (module note): raw 10 j for the C-order index j, image-max (10, 20) and image-min 0 over
    zspace, valid_range [0, 100]; steps z 3, y 2, x 1; starts z 30, y 20, x 10; default cosines."""
    var f = mi_open_volume(path)
    _require(len(f.dims) == 3 and f.dims[0] == 2 and f.dims[1] == 2 and f.dims[2] == 2, "the (2, 2, 2) shape")
    _require(len(f.affine) == 16, "the reader's own affine")
    for k in range(16):  # small-loop(the affine)
        _require(abs(f.affine[k] - _affine_word(k)) < 1e-12, "nibabel's MINC affine word " + String(k))
    _require(f.pixdim[1] == 3.0 and f.pixdim[2] == 2.0 and f.pixdim[3] == 1.0, "the zooms |step| (3, 2, 1)")
    var body = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(f.body.unsafe_ptr()))
    for z in range(2):  # small-loop(zspace)
        for y in range(2):  # small-loop(yspace)
            for x in range(2):  # small-loop(xspace)
                var j = 4 * z + 2 * y + x
                var slope = 0.1 if z == 0 else 0.2
                var v = Float64(10 * j) * slope
                var e = z + 2 * y + 4 * x
                _require(abs(body[e] - v) < 1e-12, "voxel (" + String(z) + ", " + String(y) + ", " + String(x)
                    + ") is " + String(v) + ", got " + String(body[e]))
    # lane native-fix (2026-12-08): the volume named after the reads through `body` (freed at its last named use,
    # the voxels read freed words at de88929710: test_minc1_volume and test_minc2_volume)
    _ = len(f.body)


def _affine_word(k: Int) -> Float64:
    """[[0, 0, 1, 10], [0, 2, 0, 20], [3, 0, 0, 30], [0, 0, 0, 1]]: column i the i-th dimension's (z, y, x) cosines
    times its step, the translation rot . starts."""
    var a: List[Float64] = [0.0, 0.0, 1.0, 10.0, 0.0, 2.0, 0.0, 20.0, 3.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 1.0]
    return a[k]


def test_minc2_volume() raises:
    var path = _base("minc2.mnc")
    mi_write_file(path, _minc2_bytes(_d3(2, 2, 2)))
    _minc_check(path)
    _drop(path)


def test_minc2_dimorder_short() raises:
    """SAFE INPUT (w462a, 2026-12-17): a 4-D image whose `dimorder` names three dimensions (nibabel cuts the names to
    the rank and gives one zoom per NAMED dimension): the zooms are the three steps and the fourth pixdim stays 0 (the
    reader read a fourth step past the three-entry lists, formats_minc.mojo _volume)."""
    var dims: List[Int] = [2, 2, 2, 1]
    var path = _base("minc2_short.mnc")
    mi_write_file(path, _minc2_bytes(dims))
    var f = mi_open_volume(path)
    _drop(path)
    _require(len(f.dims) == 4, "the 4-D shape")
    _require(f.pixdim[1] == 3.0 and f.pixdim[2] == 2.0 and f.pixdim[3] == 1.0, "the zooms |step| (3, 2, 1)")
    _require(f.pixdim[4] == 0.0, "no zoom for the unnamed fourth dimension, got " + String(f.pixdim[4]))


def _minc2_bytes(image_dims: List[Int]) raises -> List[UInt8]:
    """The MINC2 file of _minc_check's volume (eight voxels), its image dataset of shape `image_dims`."""
    var w = _W()
    var root_word = _superblock2(w)
    var dim_names: List[String] = [String("xspace"), String("yspace"), String("zspace")]
    var steps: List[Float64] = [1.0, 2.0, 3.0]
    var starts: List[Float64] = [10.0, 20.0, 30.0]
    var dim_addrs = List[Int]()
    for k in range(3):  # small-loop(the dimension datasets)
        var kinds: List[Int] = [0x01, 0x03, 0x08, 0x0C, 0x0C, 0x0C]
        var bodies = List[List[UInt8]]()
        bodies.append(_space(List[Int]()))
        bodies.append(_t_int(4, True))
        var zero: List[UInt8] = [0, 0, 0, 0]
        bodies.append(_compact(zero))
        bodies.append(_fixed_attr("spacing", "regular__"))
        var s: List[Float64] = [steps[k]]
        bodies.append(_f64_attr("step", s))
        var t: List[Float64] = [starts[k]]
        bodies.append(_f64_attr("start", t))
        dim_addrs.append(_ohdr(w, kinds, bodies))
    var dims_group = _group2(w, dim_names, dim_addrs)
    var raw = _W()
    for j in range(8):  # small-loop(the voxels)
        raw.le(10 * j, 2)
    var ikinds: List[Int] = [0x01, 0x03, 0x08, 0x0C, 0x0C]
    var ibodies = List[List[UInt8]]()
    ibodies.append(_space(image_dims))
    ibodies.append(_t_int(2, True))
    ibodies.append(_compact(raw.b))
    ibodies.append(_fixed_attr("dimorder", "zspace,yspace,xspace"))
    var valid: List[Float64] = [0.0, 100.0]
    ibodies.append(_f64_attr("valid_range", valid))
    var image = _ohdr(w, ikinds, ibodies)
    var mx = _W()
    mx.f64(10.0)
    mx.f64(20.0)
    var mn = _W()
    mn.f64(0.0)
    mn.f64(0.0)
    var skinds: List[Int] = [0x01, 0x03, 0x08, 0x0C]
    var maxb = List[List[UInt8]]()
    maxb.append(_space(_d1(2)))
    maxb.append(_t_float(8, False))
    maxb.append(_compact(mx.b))
    maxb.append(_fixed_attr("dimorder", "zspace"))
    var image_max = _ohdr(w, skinds, maxb)
    var minb = List[List[UInt8]]()
    minb.append(_space(_d1(2)))
    minb.append(_t_float(8, False))
    minb.append(_compact(mn.b))
    minb.append(_fixed_attr("dimorder", "zspace"))
    var image_min = _ohdr(w, skinds, minb)
    var n0: List[String] = [String("image"), String("image-max"), String("image-min")]
    var a0: List[Int] = [image, image_max, image_min]
    var zero_group = _group2(w, n0, a0)
    var n1: List[String] = [String("0")]
    var a1: List[Int] = [zero_group]
    var image_group = _group2(w, n1, a1)
    var n2: List[String] = [String("dimensions"), String("image")]
    var a2: List[Int] = [dims_group, image_group]
    var minc = _group2(w, n2, a2)
    var n3: List[String] = [String("minc-2.0")]
    var a3: List[Int] = [minc]
    var root = _group2(w, n3, a3)
    w.put(root_word, root, 8)
    _seal(w, 0, 44)
    return _bytes(w^)


def _nc_name(mut w: _W, name: String):
    w.be(name.byte_length(), 4)
    w.text(name)
    while w.at() % 4 != 0:  # small-loop(the padding)
        w.u8(0)


def _nc_text_attr(mut w: _W, name: String, value: String):
    _nc_name(w, name)
    w.be(2, 4)
    w.be(value.byte_length(), 4)
    w.text(value)
    while w.at() % 4 != 0:  # small-loop(the padding)
        w.u8(0)


def _nc_double_attr(mut w: _W, name: String, values: List[Float64]):
    _nc_name(w, name)
    w.be(6, 4)
    w.be(len(values), 4)
    for k in range(len(values)):  # small-loop(the values)
        w.f64_be(values[k])


def test_minc1_volume() raises:
    """The same volume as a NetCDF classic file (dims zspace, yspace, xspace; variables for each dimension, the image
    (short, signed__), image-max and image-min (double over zspace)); the data at each variable's begin."""
    var w = _W()
    w.text("CDF")
    w.u8(1)
    w.be(0, 4)
    var dim_names: List[String] = [String("zspace"), String("yspace"), String("xspace")]
    w.be(0x0A, 4)
    w.be(3, 4)
    for k in range(3):  # small-loop(the dimensions)
        _nc_name(w, dim_names[k])
        w.be(2, 4)
    w.be(0, 4)
    w.be(0, 4)
    w.be(0x0B, 4)
    w.be(6, 4)
    var steps: List[Float64] = [3.0, 2.0, 1.0]
    var starts: List[Float64] = [30.0, 20.0, 10.0]
    var begins = List[Int]()
    for k in range(3):  # small-loop(the dimension variables: scalar ints)
        _nc_name(w, dim_names[k])
        w.be(0, 4)
        w.be(0x0C, 4)
        w.be(3, 4)
        _nc_text_attr(w, "spacing", "regular__")
        var s: List[Float64] = [steps[k]]
        _nc_double_attr(w, "step", s)
        var t: List[Float64] = [starts[k]]
        _nc_double_attr(w, "start", t)
        w.be(4, 4)
        w.be(4, 4)
        begins.append(w.at())
        w.be(0, 4)
    _nc_name(w, "image")
    w.be(3, 4)
    w.be(0, 4)
    w.be(1, 4)
    w.be(2, 4)
    w.be(0x0C, 4)
    w.be(2, 4)
    _nc_text_attr(w, "signtype", "signed__")
    var valid: List[Float64] = [0.0, 100.0]
    _nc_double_attr(w, "valid_range", valid)
    w.be(3, 4)
    w.be(16, 4)
    begins.append(w.at())
    w.be(0, 4)
    var extremes: List[String] = [String("image-max"), String("image-min")]
    for k in range(2):  # small-loop(image-max, image-min)
        _nc_name(w, extremes[k])
        w.be(1, 4)
        w.be(0, 4)
        w.be(0, 4)
        w.be(0, 4)
        w.be(6, 4)
        w.be(16, 4)
        begins.append(w.at())
        w.be(0, 4)
    # the data: three dimension ints, the image (8 shorts), image-max, image-min
    for k in range(3):  # small-loop(the dimension variables' values)
        var put = w.at()
        w.be(0, 4)
        _put_be(w, begins[k], put)
    var image_at = w.at()
    for j in range(8):  # small-loop(the voxels)
        w.be(10 * j, 2)
    _put_be(w, begins[3], image_at)
    var max_at = w.at()
    w.f64_be(10.0)
    w.f64_be(20.0)
    _put_be(w, begins[4], max_at)
    var min_at = w.at()
    w.f64_be(0.0)
    w.f64_be(0.0)
    _put_be(w, begins[5], min_at)
    var path = _base("minc1.mnc")
    mi_write_file(path, w.b)
    _minc_check(path)
    _drop(path)


def _put_be(mut w: _W, at: Int, value: Int):
    for k in range(4):  # small-loop(a big-endian begin word)
        w.b[at + k] = UInt8((value >> (8 * (3 - k))) & 255)


# ---- .h5ad


def _field(got: H5adRead, name: String) raises -> Int:
    for k in range(len(got.r.fields)):  # small-loop(the RESULT's fields)
        if got.r.fields[k].name == name:
            return k
    raise Error("no field '" + name + "'")


def _vstr_dataset(mut w: _W, texts: List[String], encoding: String) -> Int:
    """A variable-length string dataset (its global heap written first) with an encoding-type attribute."""
    var heap = _gcol(w, _text_objects(texts))
    var kinds: List[Int] = [0x01, 0x03, 0x08, 0x0C]
    var bodies = List[List[UInt8]]()
    bodies.append(_space(_d1(len(texts))))
    bodies.append(_t_vstr())
    bodies.append(_compact(_vlen(heap, texts, 1)))
    bodies.append(_fixed_attr("encoding-type", encoding))
    return _ohdr(w, kinds, bodies)


def _array_dataset(mut w: _W, dims: List[Int], dtype: List[UInt8], data: List[UInt8], encoding: String) -> Int:
    var kinds: List[Int] = [0x01, 0x03, 0x08, 0x0C]
    var bodies = List[List[UInt8]]()
    bodies.append(_space(dims))
    bodies.append(dtype.copy())
    bodies.append(_compact(data))
    bodies.append(_fixed_attr("encoding-type", encoding))
    return _ohdr(w, kinds, bodies)


def _anndata(path: String) raises:
    """An AnnData file at `path`: X a 3 x 2 CSR matrix, obs a dataframe (index c0..c2, a categorical column), var a
    dataframe (index g0, g1; no columns), uns a dict with one numeric scalar."""
    var w = _W()
    var root_word = _superblock2(w)
    # X: csr_matrix (data float32 [1, 2, 3], indices int32 [0, 1, 1], indptr int64 [0, 1, 2, 3], shape [3, 2])
    var data = _W()
    data.le(Int(bitcast[DType.uint32](Float32(1.0))), 4)
    data.le(Int(bitcast[DType.uint32](Float32(2.0))), 4)
    data.le(Int(bitcast[DType.uint32](Float32(3.0))), 4)
    var x_data = _array_dataset(w, _d1(3), _t_float(4, False), data.b, "array")
    var idx = _W()
    idx.le(0, 4)
    idx.le(1, 4)
    idx.le(1, 4)
    var x_indices = _array_dataset(w, _d1(3), _t_int(4, True), idx.b, "array")
    var ptr = _W()
    for v in range(4):  # small-loop(indptr)
        ptr.le(v, 8)
    var x_indptr = _array_dataset(w, _d1(4),_t_int(8, True), ptr.b, "array")
    var shape = _W()
    shape.le(3, 8)
    shape.le(2, 8)
    var xk: List[Int] = [0x06, 0x06, 0x06, 0x0C, 0x0C]
    var xb = List[List[UInt8]]()
    xb.append(_link("data", x_data))
    xb.append(_link("indices", x_indices))
    xb.append(_link("indptr", x_indptr))
    xb.append(_fixed_attr("encoding-type", "csr_matrix"))
    xb.append(_attr("shape", _t_int(8, True), _space(_d1(2)), shape.b))
    var x = _ohdr(w, xk, xb)
    # obs: dataframe, _index "_index", column-order ["cell_type"]; cell_type categorical codes int8 [0, 1, 0],
    # categories ["B", "T"], ordered False
    var obs_index = _vstr_dataset(w, _s3("c0", "c1", "c2"), "string-array")
    var codes: List[UInt8] = [0, 1, 0]
    var cat_codes = _array_dataset(w, _d1(3), _t_int(1, True), codes, "array")
    var cat_values = _vstr_dataset(w, _s2("B", "T"), "string-array")
    var no: List[UInt8] = [0]
    var ck: List[Int] = [0x06, 0x06, 0x0C, 0x0C]
    var cb = List[List[UInt8]]()
    cb.append(_link("categories", cat_values))
    cb.append(_link("codes", cat_codes))
    cb.append(_fixed_attr("encoding-type", "categorical"))
    cb.append(_attr("ordered", _t_bool(), _space(List[Int]()), no))
    var cell_type = _ohdr(w, ck, cb)
    var order_texts: List[String] = [String("cell_type")]
    var order_heap = _gcol(w, _text_objects(order_texts))
    var ok: List[Int] = [0x06, 0x06, 0x0C, 0x0C, 0x0C]
    var ob = List[List[UInt8]]()
    ob.append(_link("_index", obs_index))
    ob.append(_link("cell_type", cell_type))
    ob.append(_fixed_attr("encoding-type", "dataframe"))
    ob.append(_fixed_attr("_index", "_index"))
    ob.append(_attr("column-order", _t_vstr(), _space(_d1(1)), _vlen(order_heap, order_texts, 1)))
    var obs = _ohdr(w, ok, ob)
    # var: dataframe, index g0, g1, column-order an empty float64 array (anndata's empty form)
    var var_index = _vstr_dataset(w, _s2("g0", "g1"), "string-array")
    var empty = List[UInt8]()
    var vk: List[Int] = [0x06, 0x0C, 0x0C, 0x0C]
    var vb = List[List[UInt8]]()
    vb.append(_link("_index", var_index))
    vb.append(_fixed_attr("encoding-type", "dataframe"))
    vb.append(_fixed_attr("_index", "_index"))
    vb.append(_attr("column-order", _t_float(8, False), _space(_d1(0)), empty))
    var var_group = _ohdr(w, vk, vb)
    # uns: dict with n = 5 (int64 numeric-scalar)
    var five = _W()
    five.le(5, 8)
    var n = _array_dataset(w, List[Int](), _t_int(8, True), five.b, "numeric-scalar")
    var uk: List[Int] = [0x06, 0x0C]
    var ub = List[List[UInt8]]()
    ub.append(_link("n", n))
    ub.append(_fixed_attr("encoding-type", "dict"))
    var uns = _ohdr(w, uk, ub)
    var rk: List[Int] = [0x06, 0x06, 0x06, 0x06, 0x0C]
    var rb = List[List[UInt8]]()
    rb.append(_link("X", x))
    rb.append(_link("obs", obs))
    rb.append(_link("var", var_group))
    rb.append(_link("uns", uns))
    rb.append(_fixed_attr("encoding-type", "anndata"))
    var root = _ohdr(w, rk, rb)
    w.put(root_word, root, 8)
    _seal(w, 0, 44)
    mi_write_file(path, w.b)


def test_h5ad_read() raises:
    """`_anndata`'s file read through the reader's body: every element named and kinded, its values as written."""
    var path = _base("adata.h5ad")
    _anndata(path)
    var f = h5_open(path)
    var out = H5adRead()
    h5ad_element(f, out, String(""))
    var keys: List[String] = [String("X"), String("obs"), String("obs/cell_type"), String("uns"), String("uns/n"),
                              String("var")]
    var kinds: List[String] = [String("csr_matrix"), String("dataframe"), String("categorical"), String("dict"),
                               String("numeric-scalar"), String("dataframe")]
    _require(len(out.keys) == len(keys), "six elements, got " + String(len(out.keys)))
    for k in range(len(keys)):  # small-loop(the elements)
        _require(out.keys[k] == keys[k] and out.kinds[k] == kinds[k], "element " + String(k) + ": " + keys[k] + " ("
            + kinds[k] + "), got " + out.keys[k] + " (" + out.kinds[k] + ")")
    ref xd = out.r.fields[_field(out, "X.data")]
    _require(xd.dtype == FN_F32 and xd.rows == 3, "X.data: three float32 values")
    var xdp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(xd.data.unsafe_ptr()))
    _require(xdp[0] == 1.0 and xdp[1] == 2.0 and xdp[2] == 3.0, "X.data [1, 2, 3]")
    ref xi = out.r.fields[_field(out, "X.indices")]
    # the width stored (int32), as h5py hands it back to anndata (formats/h5ad_read.mojo THE WIDTHS, since 4381d2b14f:
    # the reader widened to int64 before); the pointers were written int64
    var xip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(xi.data.unsafe_ptr()))
    _require(xi.dtype == FN_I32 and xi.rows == 3 and xip[0] == 0 and xip[1] == 1 and xip[2] == 1,
             "X.indices as stored, int32 [0, 1, 1]")
    ref xt = out.r.fields[_field(out, "X.indptr")]
    _require(xt.dtype == FN_I64 and xt.rows == 4, "X.indptr as stored, int64")
    for k in range(4):  # small-loop(the pointers)
        _require(_i64_at(xt, k) == k, "X.indptr [0, 1, 2, 3]")
    ref xs = out.r.fields[_field(out, "X.shape")]
    _require(_i64_at(xs, 0) == 3 and _i64_at(xs, 1) == 2, "X.shape (3, 2)")
    ref oi = out.r.fields[_field(out, "obs.index")]
    var oiw: List[UInt8] = [99, 48, 0, 99, 49, 0, 99, 50, 0]
    _require(oi.dtype == FN_TEXT and oi.rows == 3 and len(oi.data) == len(oiw), "obs.index: three names")
    for k in range(len(oiw)):  # small-loop(the text bytes)
        _require(oi.data[k] == oiw[k], "obs.index c0, c1, c2")
    ref oc = out.r.fields[_field(out, "obs.columns")]
    _require(oc.rows == 1, "obs.columns: the column-order attribute (one name)")
    ref cc = out.r.fields[_field(out, "obs/cell_type.codes")]
    _require(cc.dtype == MEMBER_I8 and cc.rows == 3 and cc.data[0] == 0 and cc.data[1] == 1
             and cc.data[2] == 0, "the categorical's codes as stored, int8 [0, 1, 0]")
    ref cat = out.r.fields[_field(out, "obs/cell_type.categories")]
    _require(cat.dtype == FN_TEXT and cat.rows == 2 and cat.data[0] == 66 and cat.data[2] == 84,
             "the categories 'B', 'T'")
    ref co = out.r.fields[_field(out, "obs/cell_type.ordered")]
    _require(_i64_at(co, 0) == 0, "ordered False")
    ref un = out.r.fields[_field(out, "uns/n")]
    _require(un.dtype == FN_I64 and un.rank == 0 and _i64_at(un, 0) == 5, "uns/n: an int64 scalar 5")
    ref vc = out.r.fields[_field(out, "var.columns")]
    _require(vc.rows == 0, "var.columns: an empty column-order (a float64 array of none)")
    # a key the file does not hold: h5py's KeyError
    var refused = False
    try:
        var again = H5adRead()
        h5ad_element(f, again, String("obsm/X_pca"))
    except error:
        refused = String(error).startswith("KeyError")
    _require(refused, "a missing key is h5py's KeyError")
    _drop(path)


def _str_index_file(path: String, missing: Bool) raises:
    """The obs frame anndata writes under pandas 3 (its text index a `str` array: _io/specs/methods.py `write_nullable`):
    `_index` a group of encoding-type nullable-string-array and na-value "NaN" holding `values` (c0, c1) and the bool
    `mask` (the second name marked when `missing`); no columns."""
    var w = _W()
    var root_word = _superblock2(w)
    var values = _vstr_dataset(w, _s2("c0", "c1"), "string-array")
    var marks: List[UInt8] = [0, UInt8(1) if missing else UInt8(0)]
    var mask = _array_dataset(w, _d1(2), _t_bool(), marks, "array")
    var ik: List[Int] = [0x06, 0x06, 0x0C, 0x0C]
    var ib = List[List[UInt8]]()
    ib.append(_link("mask", mask))
    ib.append(_link("values", values))
    ib.append(_fixed_attr("encoding-type", "nullable-string-array"))
    ib.append(_fixed_attr("na-value", "NaN"))
    var index = _ohdr(w, ik, ib)
    var empty = List[UInt8]()
    var ok: List[Int] = [0x06, 0x0C, 0x0C, 0x0C]
    var ob = List[List[UInt8]]()
    ob.append(_link("_index", index))
    ob.append(_fixed_attr("encoding-type", "dataframe"))
    ob.append(_fixed_attr("_index", "_index"))
    ob.append(_attr("column-order", _t_float(8, False), _space(_d1(0)), empty))
    var obs = _ohdr(w, ok, ob)
    var rk: List[Int] = [0x06, 0x0C]
    var rb = List[List[UInt8]]()
    rb.append(_link("obs", obs))
    rb.append(_fixed_attr("encoding-type", "anndata"))
    var root = _ohdr(w, rk, rb)
    w.put(root_word, root, 8)
    _seal(w, 0, 44)
    mi_write_file(path, w.b)


def test_h5ad_str_index() raises:
    """lane w855: a frame whose index is a nullable-string-array group (`_str_index_file`: anndata with pandas 3) reads
    as the frame's index, c0 and c1, as a string-array one does; the same index with a name marked missing is refused by
    its path (its place in `values` holds "", which would pass as a name)."""
    var path = _base("str-index.h5ad")
    try:
        _str_index_file(path, False)
        var f = h5_open(path)
        var out = H5adRead()
        h5ad_element(f, out, String(""))
        _require(len(out.keys) == 1 and out.keys[0] == "obs" and out.kinds[0] == "dataframe", "one element, obs")
        ref oi = out.r.fields[_field(out, "obs.index")]
        var want: List[UInt8] = [99, 48, 0, 99, 49, 0]
        _require(oi.dtype == FN_TEXT and oi.rows == 2 and len(oi.data) == len(want), "obs.index: two names")
        for k in range(len(want)):  # small-loop(the text bytes)
            _require(oi.data[k] == want[k], "obs.index c0, c1")
        _str_index_file(path, True)
        var g = h5_open(path)
        var again = H5adRead()
        var said = String("")
        try:
            h5ad_element(g, again, String(""))
        except error:
            said = String(error)
        _require(said.startswith("ValueError") and said.find("'obs/_index' has a missing value") >= 0,
                 "an index with a missing name is refused: " + said)
    finally:
        _drop(path)


def _nul_texts(data: List[UInt8]) -> List[String]:
    """A TEXT field's items (each NUL-ended)."""
    var out = List[String]()
    var item = List[UInt8]()
    for k in range(len(data)):  # small-loop(the field's bytes)
        if data[k] == 0:
            out.append(String(StringSlice(unsafe_from_utf8=Span(item))))
            item = List[UInt8]()
        else:
            item.append(data[k])
    return out^


def _read_by_name(path: String, keys: List[String], given: Bool) raises -> Tuple[List[String], List[String]]:
    """adapters.h5ad.read_h5ad(path, keys=keys or None) through the function's own plan and entry (the call every
    adapter makes): the container it answers (lane w630, task L7: the RESULT's one field `adata` = [family, handle],
    a SingleCellData state), as each element's name (its .h5ad path, formats/single_cell_data.mojo
    `scd_element_names`) and kind word. The state and the RESULT are released."""
    var fn_path = String("adapters.h5ad.read_h5ad")
    var plan = routed_plan(fn_path, fn_h5ad_route(function_table(fn_path)))
    var names: List[String] = [String("path")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, path.copy()))
    if given:
        var joined = String("")
        for k in range(len(keys)):  # small-loop(a few keys)
            if k > 0:
                joined += chr(31)
            joined += keys[k]
        var v = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
        v.texts = keys.copy()
        names.append(String("keys"))
        values.append(v^)
    var handle = plan_run(plan, names, values, List[String](), List[FunctionView](), List[FunctionView]())
    var names_read = List[String]()
    var kinds = List[String]()
    try:
        var r = result_at(handle)
        _require(len(r[].arrays) == 1 and r[].arrays[0].name == "adata" and r[].arrays[0].rows == 2,
                 "read_h5ad answers one field, adata = [family, handle]")
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(r[].arrays[0].data.unsafe_ptr()))
        _require(Int(words[0]) == SCD_FAMILY, "adata's family is SINGLE_CELL_DATA (80)")
        var state = Int(words[1])
        try:
            var s = scd_state_of(member_state_at(SCD_FAMILY, state)[].state)
            names_read = scd_element_names(s[])
            for i in range(len(s[].elements)):  # small-loop(the container's elements)
                if s[].elements[i].live:
                    kinds.append(scd_kind_word(s[].elements[i].kind))
        finally:
            member_state_free(SCD_FAMILY, state)
    finally:
        result_release(handle)
    return (names_read^, kinds^)


def _holds(items: List[String], word: String) -> Bool:
    for k in range(len(items)):  # small-loop(a few names)
        if items[k] == word:
            return True
    return False


def test_read_h5ad_by_name() raises:
    """read_h5ad called by its public name (2026-12-16; before, only the reader's body was checked here and the public
    function had a refusal case alone), on `_anndata`'s file, answering the container (lane w630, task L7): keys=None
    holds every element in order (the uns group itself is the slot, no element); keys=['obs'] obs's index and its
    column and nothing else; keys=['uns/n'] that scalar alone; keys=[] nothing; a key the file does not hold is h5py's
    KeyError."""
    var path = _base("byname.h5ad")
    _anndata(path)
    try:
        var all = _read_by_name(path, List[String](), False)
        var want: List[String] = [String("X"), String("obs"), String("obs/cell_type"), String("uns/n"),
                                  String("var")]
        var kinds: List[String] = [String("csr_matrix"), String("string-array"), String("categorical"),
                                   String("numeric-scalar"), String("string-array")]
        _require(len(all[0]) == len(want), "keys=None held " + String(len(all[0])) + " elements, not five")
        for k in range(len(want)):  # small-loop(the elements)
            _require(all[0][k] == want[k] and all[1][k] == kinds[k], "keys=None element " + String(k) + " is "
                + all[0][k] + " (" + all[1][k] + "), not " + want[k] + " (" + kinds[k] + ")")
        var obs: List[String] = [String("obs")]
        var some = _read_by_name(path, obs, True)
        _require(len(some[0]) == 2 and some[0][0] == "obs" and some[0][1] == "obs/cell_type",
                 "keys=['obs'] did not read obs's index and its column alone")
        var n: List[String] = [String("uns/n")]
        var one = _read_by_name(path, n, True)
        _require(len(one[0]) == 1 and one[0][0] == "uns/n" and one[1][0] == "numeric-scalar",
                 "keys=['uns/n'] did not read the scalar alone")
        var none = _read_by_name(path, List[String](), True)
        _require(len(none[0]) == 0, "keys=[] read " + String(len(none[0])) + " elements")
        var missing: List[String] = [String("obsm/X_pca")]
        var refused = False
        try:
            _ = _read_by_name(path, missing, True)
        except error:
            refused = String(error).find("KeyError") >= 0
        _require(refused, "a key the file does not hold is not h5py's KeyError")
    finally:
        _drop(path)


def test_refusals_by_name() raises:
    """A filter that is not read (szip) is refused by its registered name; a non-HDF5 file by h5py's words."""
    var path = _base("not.h5")
    var junk: List[UInt8] = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    mi_write_file(path, junk)
    var refused = False
    try:
        _ = h5_open(path)
    except error:
        refused = String(error).find("file signature not found") >= 0
    _require(refused, "a file without the HDF5 signature")
    _drop(path)
    var w = _W()
    var entry = _superblock0(w)
    var pipeline = _W()
    pipeline.u8(2)
    pipeline.u8(1)
    pipeline.le(4, 2)
    pipeline.le(0, 2)
    pipeline.le(0, 2)
    var layout = _W()
    layout.u8(3)
    layout.u8(2)
    layout.u8(2)
    layout.undef()
    layout.le(2, 4)
    layout.le(4, 4)
    var kinds: List[Int] = [0x01, 0x03, 0x0B, 0x08]
    var bodies = List[List[UInt8]]()
    bodies.append(_space1(_d1(4)))
    bodies.append(_t_int(4, True))
    bodies.append(pipeline.b.copy())
    bodies.append(layout.b.copy())
    var d = _oh1(w, kinds, bodies)
    var names: List[String] = [String("f")]
    var addrs: List[Int] = [d]
    var root = _group_v1(w, names, addrs)
    w.put(entry + 8, root, 8)
    var p2 = _base("szip.h5")
    mi_write_file(p2, w.b)
    var f = h5_open(p2)
    var o = h5_object(f, h5_path(f, "f"))
    refused = False
    try:
        _ = h5_read_data(f, o, "f")
    except error:
        var text = String(error)
        refused = text.startswith("NotImplementedError") and text.find("szip") >= 0
    _require(refused, "the szip filter is refused by its name")
    _drop(p2)


# ---- audit-dist (2026-12-07): the metadata checksum, and the three structures the lane's fixtures did not hold (a
# paged fixed array, dense links, a two-level version 2 B-tree), each built field by field from the specification
# (III.A.2 version 2 B-trees, III.G fractal heap, VII fixed array), plus the cycle and corruption refusals.


def test_lookup3_known_answers() raises:
    """h5_lookup3 is lookup3.c's hashlittle: Bob Jenkins' own test vectors (driver5)."""
    var w = _W()
    w.text("Four score and seven years ago")
    var at = Int(w.b.unsafe_ptr())
    _require(Int(h5_lookup3(at, 0)) == 0xDEADBEEF, "hashlittle(\"\", 0, 0) is 0xdeadbeef")
    _require(Int(h5_lookup3(at, 30)) == 0x17770551, "hashlittle(\"Four score ...\", 30, 0) is 0x17770551, got "
        + String(Int(h5_lookup3(at, 30))))
    _require(Int(h5_lookup3(at, 30, -1, UInt32(1))) == 0xCD628161, "hashlittle(\"Four score ...\", 30, 1) is 0xcd628161")
    _ = w.b.unsafe_ptr()


def _scalar_i32(mut w: _W, value: Int) -> Int:
    """A scalar int32 dataset (compact), version 2 object header; its address."""
    var v = _W()
    v.le(value, 4)
    var kinds: List[Int] = [0x01, 0x03, 0x08]
    var bodies = List[List[UInt8]]()
    bodies.append(_space(List[Int]()))
    bodies.append(_t_int(4, True))
    bodies.append(_compact(v.b))
    return _ohdr(w, kinds, bodies)


def _raises_with(path: String, part: String, words: String) raises -> Bool:
    """True when reading `part` of the file at `path` (its links, then the dataset) raises an error holding `words`."""
    try:
        var f = h5_open(path)
        var o = h5_object(f, h5_path(f, part))
        _ = h5_read_data(f, o, part)
    except error:
        return String(error).find(words) >= 0
    return False


def test_fixed_array_paged() raises:
    """A chunked int32 dataset of 5 elements in chunks of 1 (layout version 4, fixed array index "FAHD" / "FADB"
    with page bits 1: 2-entry pages, 3 pages, the bitmap 0b101 most significant bit first: page 1 never written, so
    chunks 2 and 3 hold the fill value 9); chunk k holds 100 + k. The pages follow the data block (prefix, bitmap,
    checksum), each page its entries then its checksum (the last page one entry)."""
    var w = _W()
    var root_word = _superblock2(w)
    var chunk_at = List[Int]()
    for k in range(5):  # small-loop(the chunks)
        if k == 2 or k == 3:
            chunk_at.append(-1)
            continue
        chunk_at.append(w.at())
        w.le(100 + k, 4)
    w.pad8()
    var fahd = w.at()
    w.text("FAHD")
    w.u8(0)  # version
    w.u8(0)  # client: unfiltered chunks
    w.u8(8)  # entry size: one address
    w.u8(1)  # page bits
    w.le(5, 8)  # max entries
    var block_word = w.at()
    w.le(0, 8)  # data block address (below)
    w.le(0, 4)  # checksum
    var fadb = w.at()
    w.text("FADB")
    w.u8(0)
    w.u8(0)
    w.le(fahd, 8)
    w.u8(0xA0)  # pages 0 and 2 written
    w.le(0, 4)
    _seal(w, fadb, 6 + 8 + 1)
    for page in range(3):  # small-loop(the pages)
        var page_at = w.at()
        var entries = 2 if page < 2 else 1
        for e in range(entries):  # small-loop(a page's entries)
            var k = 2 * page + e
            if chunk_at[k] < 0:
                w.undef()
            else:
                w.le(chunk_at[k], 8)
        w.le(0, 4)
        if page != 1:
            _seal(w, page_at, 8 * entries)
    w.put(block_word, fadb, 8)
    _seal(w, fahd, 8 + 8 + 8)
    var layout = _W()
    layout.u8(4)  # version 4
    layout.u8(2)  # chunked
    layout.u8(0)  # flags
    layout.u8(2)  # dimensionality: the chunk's axis and the element size
    layout.u8(4)  # dimension words of 4 bytes
    layout.le(1, 4)
    layout.le(4, 4)
    layout.u8(3)  # fixed array index
    layout.u8(1)  # page bits
    layout.le(fahd, 8)
    var fill = _W()
    fill.u8(2)
    fill.u8(2)
    fill.u8(0)
    fill.u8(1)
    fill.le(4, 4)
    fill.le(9, 4)
    var kinds: List[Int] = [0x01, 0x03, 0x05, 0x08]
    var bodies = List[List[UInt8]]()
    bodies.append(_space(_d1(5)))
    bodies.append(_t_int(4, True))
    bodies.append(fill.b.copy())
    bodies.append(layout.b.copy())
    var x = _ohdr(w, kinds, bodies)
    var names: List[String] = [String("x")]
    var addrs: List[Int] = [x]
    var root = _group2(w, names, addrs)
    w.put(root_word, root, 8)
    _seal(w, 0, 44)
    var path = _base("farray.h5")
    mi_write_file(path, w.b)
    var f = h5_open(path)
    var o = h5_object(f, h5_path(f, "x"))
    _require(o.index == H5I_FIXED_ARRAY and len(o.chunk) == 1 and o.chunk[0] == 1, "a fixed array index of chunks of 1")
    var d = h5_read_data(f, o, "x")
    var got = List[Int32](length=5, fill=0)
    h5_numbers_into(f, d, o.type_index, 4, 0, Int(got.unsafe_ptr()), FN_I32)
    var want: List[Int] = [100, 101, 9, 9, 104]
    for k in range(5):  # small-loop(the elements)
        _require(got[k] == Int32(want[k]), "fixed array element " + String(k) + " is " + String(want[k]) + ", got "
            + String(got[k]))
    _drop(path)
    # a changed entry count: the fixed array header's checksum no longer matches
    w.b[fahd + 8] = 4
    var bad = _base("farray-bad.h5")
    mi_write_file(bad, w.b)
    _require(_raises_with(bad, "x", "metadata checksum does not match"), "a changed fixed array header is refused")
    _drop(bad)


# ---- the chunk indexes of datasets with unlimited dimensions (the specification's extensible array index and version 2
# B-tree record types 10 and 11), built field by field


def _space_max(dims: List[Int], maxdims: List[Int]) -> List[UInt8]:
    """A dataspace message version 2 with its maximum dimensions (-1: unlimited)."""
    var w = _W()
    w.u8(2)
    w.u8(len(dims))
    w.u8(1)
    w.u8(1)
    for k in range(len(dims)):  # small-loop(the dims)
        w.le(dims[k], 8)
    for k in range(len(dims)):  # small-loop(the maximum dims: all bits set for -1)
        w.le(maxdims[k], 8)
    return _bytes(w^)


def _unlimited_file(mut w: _W, root_word: Int, dims: List[Int], maxdims: List[Int], index: Int, params: List[Int], address: Int,
                    path: String) raises:
    """The int32 dataset 'x' of chunks of one element, the fill value 9, its chunk index of the type `index` with the
    creation values `params` (a byte each) at `address`; the file written to `path`."""
    var layout = _W()
    layout.u8(4)
    layout.u8(2)
    layout.u8(0)
    layout.u8(len(dims) + 1)
    layout.u8(4)
    for _ in range(len(dims)):  # small-loop(the chunk's axes)
        layout.le(1, 4)
    layout.le(4, 4)
    layout.u8(index)
    for k in range(len(params)):  # small-loop(the creation values)
        layout.u8(params[k])
    layout.le(address, 8)
    var fill = _W()
    fill.u8(2)
    fill.u8(2)
    fill.u8(0)
    fill.u8(1)
    fill.le(4, 4)
    fill.le(9, 4)
    var kinds: List[Int] = [0x01, 0x03, 0x05, 0x08]
    var bodies = List[List[UInt8]]()
    bodies.append(_space_max(dims, maxdims))
    bodies.append(_t_int(4, True))
    bodies.append(fill.b.copy())
    bodies.append(layout.b.copy())
    var x = _ohdr(w, kinds, bodies)
    var names: List[String] = [String("x")]
    var addrs: List[Int] = [x]
    var root = _group2(w, names, addrs)
    w.put(root_word, root, 8)
    _seal(w, 0, 44)
    mi_write_file(path, w.b)


def _x_values(path: String, count: Int, name: String = "x") raises -> List[Int32]:
    var f = h5_open(path)
    var o = h5_object(f, h5_path(f, name))
    var d = h5_read_data(f, o, name)
    _require(d.count == count, name + " holds " + String(count) + " elements")
    var got = List[Int32](length=count, fill=0)
    h5_numbers_into(f, d, o.type_index, f.types[o.type_index].size, 0, Int(got.unsafe_ptr()), FN_I32)
    return got^


def _ext_entries(mut w: _W, chunk_at: List[Int], first: Int, count: Int):
    for k in range(first, first + count):  # small-loop(a block's entries: the chunks' addresses, -1 the undefined one)
        w.le(chunk_at[k], 8)


def _ext_block(mut w: _W, eahd: Int, chunk_at: List[Int], first: Int, count: Int) -> Int:
    """A data block of `count` entries from number `first` on: signature, version, client, header address, its place behind the
    index block's one entry in 1 byte, then the entries and the checksum; 8 entries are two pages of 4, the checksum in front of
    them and one behind each. The first page is left without its checksum: its bit is not set, so it is not read."""
    var at = w.at()
    w.text("EADB")
    w.u8(0)
    w.u8(0)
    w.le(eahd, 8)
    w.u8(first - 1)
    if count <= 4:
        _ext_entries(w, chunk_at, first, count)
        w.le(0, 4)
        _seal(w, at, 15 + 8 * count)
        return at
    w.le(0, 4)
    _seal(w, at, 15)
    _ext_entries(w, chunk_at, first, 4)
    w.le(0, 4)
    var page = w.at()
    _ext_entries(w, chunk_at, first + 4, 4)
    w.le(0, 4)
    _seal(w, page, 32)
    return at


def _ext_array_file(path: String, dims: List[Int], maxdims: List[Int], present: List[Int], twice: Bool) raises:
    """An extensible array of at most 2^8 entries: 1 in the index block; data blocks of at least 2 entries; super blocks of at
    least 2 pointers; pages of 4. So groups 0 (one block, entries 1 and 2) and 1 (one, 3 to 6) are named by the index block,
    group 2 (two of 4: 7 to 14) and group 3 (two of 8, paged: 15 to 30) by super blocks, groups 4 to 7 not written. Chunk
    k of `present` holds 100 + k. `twice`: group 2's two pointers name one block."""
    var w = _W()
    var root_word = _superblock2(w)
    var chunk_at = List[Int](length=31, fill=-1)
    for k in range(len(present)):  # small-loop(the chunks written)
        chunk_at[present[k]] = w.at()
        w.le(100 + present[k], 4)
    w.pad8()
    var eahd = w.at()
    w.text("EAHD")
    w.u8(0)  # version
    w.u8(0)  # client: unfiltered chunks
    w.u8(8)  # entry size
    w.u8(8)  # the bits of the most entries
    w.u8(1)  # entries in the index block
    w.u8(2)  # least entries of a data block
    w.u8(2)  # least pointers of a super block
    w.u8(2)  # the bits of a page's entries
    for _ in range(6):  # small-loop(six statistics: not read)
        w.le(0, 8)
    var block_word = w.at()
    w.le(0, 8)
    w.le(0, 4)
    var g0 = _ext_block(w, eahd, chunk_at, 1, 2)
    var g1 = _ext_block(w, eahd, chunk_at, 3, 4)
    var g2 = _ext_block(w, eahd, chunk_at, 11, 4)
    var g3 = _ext_block(w, eahd, chunk_at, 15, 8)
    var s2 = w.at()
    w.text("EASB")
    w.u8(0)
    w.u8(0)
    w.le(eahd, 8)
    w.u8(6)
    w.le(g2 if twice else -1, 8)
    w.le(g2, 8)
    w.le(0, 4)
    _seal(w, s2, 15 + 16)
    var s3 = w.at()
    w.text("EASB")
    w.u8(0)
    w.u8(0)
    w.le(eahd, 8)
    w.u8(14)
    w.u8(0x40)  # of the first block's two pages the second is written
    w.u8(0)
    w.le(g3, 8)
    w.undef()
    w.le(0, 4)
    _seal(w, s3, 15 + 2 + 16)
    var eaib = w.at()
    w.text("EAIB")
    w.u8(0)
    w.u8(0)
    w.le(eahd, 8)
    _ext_entries(w, chunk_at, 0, 1)
    w.le(g0, 8)
    w.le(g1, 8)
    w.le(s2, 8)
    w.le(s3, 8)
    for _ in range(4):  # small-loop(groups 4 to 7)
        w.undef()
    w.le(0, 4)
    _seal(w, eaib, 14 + 8 + 16 + 48)
    w.put(block_word, eaib, 8)
    _seal(w, eahd, 12 + 48 + 8)
    var params: List[Int] = [8, 1, 2, 2, 2]
    _unlimited_file(w, root_word, dims, maxdims, 4, params, eahd, path)


def test_extensible_array() raises:
    """Twenty elements of which the chunks 0 (the index block), 2 (group 0), 5 (group 1), 12 (group 2) and 19 (group 3, its
    second page) are written, the others the fill value 9. Then (2, 3) elements whose second dimension is the unlimited one:
    chunk (r, c) is entry 2 c + r, so with all six written the rows are 100 102 104 and 101 103 105. Then a data block two
    pointers name, refused."""
    var path = _base("ext-array.h5")
    var present: List[Int] = [0, 2, 5, 12, 19]
    _ext_array_file(path, _d1(20), _d1(-1), present, False)
    var got = _x_values(path, 20)
    for k in range(20):  # small-loop(the elements)
        var want = 100 + k if (k == 0 or k == 2 or k == 5 or k == 12 or k == 19) else 9
        _require(got[k] == Int32(want), "extensible array element " + String(k) + " is " + String(want) + ", got "
            + String(got[k]))
    var six: List[Int] = [0, 1, 2, 3, 4, 5]
    _ext_array_file(path, _d2(2, 3), _d2(2, -1), six, False)
    var turned = _x_values(path, 6)
    var rows: List[Int] = [100, 102, 104, 101, 103, 105]
    for k in range(6):  # small-loop(the elements)
        _require(turned[k] == Int32(rows[k]), "an unlimited second dimension: element " + String(k) + " is " + String(rows[k])
            + ", got " + String(turned[k]))
    _ext_array_file(path, _d1(20), _d1(-1), present, True)
    var refused = _raises_with(path, "x", "an extensible array block reached twice")
    _drop(path)
    _require(refused, "a data block two pointers name is refused")


def test_btree2_chunks() raises:
    """A (2, 3) dataset of two unlimited dimensions: a version 2 B-tree of one leaf whose records (type 10: the chunk's address
    and its place, 8 bytes an axis) name five chunks, (r, c) holding 10 r + c; the sixth, (1, 2), holds the fill value 9. The
    same tree called type 5, links, is refused."""
    var path = _base("btree2-chunks.h5")
    for kind in range(10, 4, -5):  # small-loop(10, then 5)
        var w = _W()
        var root_word = _superblock2(w)
        var chunk_at = List[Int]()
        for k in range(5):  # small-loop(the chunks)
            chunk_at.append(w.at())
            w.le(10 * (k // 3) + k % 3, 4)
        w.pad8()
        var leaf = w.at()
        w.text("BTLF")
        w.u8(0)
        w.u8(kind)
        for k in range(5):  # small-loop(the records)
            w.le(chunk_at[k], 8)
            w.le(k // 3, 8)
            w.le(k % 3, 8)
        w.le(0, 4)
        _seal(w, leaf, 6 + 24 * 5)
        var bthd = w.at()
        w.text("BTHD")
        w.u8(0)
        w.u8(kind)
        w.le(512, 4)
        w.le(24, 2)
        w.le(0, 2)
        w.u8(100)
        w.u8(40)
        w.le(leaf, 8)
        w.le(5, 2)
        w.le(5, 8)
        w.le(0, 4)
        _seal(w, bthd, 18 + 8 + 8)
        var params: List[Int] = [0, 2, 0, 0, 100, 40]
        _unlimited_file(w, root_word, _d2(2, 3), _d2(-1, -1), 5, params, bthd, path)
        if kind == 10:
            var got = _x_values(path, 6)
            var want: List[Int] = [0, 1, 2, 10, 11, 9]
            for k in range(6):  # small-loop(the elements)
                _require(got[k] == Int32(want[k]), "B-tree chunk " + String(k) + " is " + String(want[k]) + ", got "
                    + String(got[k]))
        else:
            _require(_raises_with(path, "x", "a chunk index B-tree of type 5"), "another tree's records are not chunks")
    _drop(path)


# ---- files h5py 3.16.0 wrote, their long runs of one byte counted: `_spread`'s words are bytes in hex; z and a number, so many
# bytes of 0; f and a number, so many of ff; u and a number, so many entries of a filtered chunk that is not there (ff eight
# times, 0 six times). "X" is the dataset of each


def _spread(text: String) raises -> List[UInt8]:
    var out = List[UInt8]()
    var words = text.split(" ")
    for w in range(len(words)):  # small-loop(a few dozen words)
        var word = String(words[w])
        var d = word.as_bytes()
        if len(d) == 0:
            continue
        var kind = Int(d[0])
        if len(d) < 6 and (kind == 122 or kind == 117 or kind == 102):  # (no word of bytes so short starts with an f)
            var n = 0
            for k in range(1, len(d)):  # small-loop(a count's digits)
                n = 10 * n + Int(d[k]) - 48
            for _ in range(n):  # small-loop(a run: at most some thousand bytes)
                if kind == 117:
                    for j in range(14):  # small-loop(one entry)
                        out.append(UInt8(255) if j < 8 else UInt8(0))
                else:
                    out.append(UInt8(255) if kind == 102 else UInt8(0))
            continue
        for k in range(0, len(d) - 1, 2):  # small-loop(a word's bytes)
            var byte = 0
            for j in range(2):  # small-loop(two digits, lower case)
                var v = Int(d[k + j])
                byte = 16 * byte + (v - 48 if v < 58 else v - 87)
            out.append(UInt8(byte))
    return out^


def _real_index(which: Int) -> String:
    """The chunk indexes of files written by libver v110, int8 in chunks of one element, the fill value 9: 0 an extensible array
    whose unlimited dimension is the second; 1 one long enough for super blocks and paged data blocks; 2 one of deflated chunks;
    3 a version 2 B-tree; 4 one of deflated chunks."""
    if which == 0:
        return String("894844460d0a1a0a030808000000000000000000ffffffffffffffff03080000000000003000000000000000208d273b4f484452020078021200000000 f16 0a0200010000060c000001000158b3000000000000000048 z74 09f8c9854f484452020100010124000002020101030000000000000028000000000000000300000000000000ffffffffffffffff030c000110080000010000000000080005070001032b010000000908160000040200030101010104200404100abf01000000000000009f z161 7a0aa5db45414844000008200410040a z16 0200000000000000ac020000000000007700000000000000540000000000000007020000000000003676ff6c454149420000bf010000000000000008000000000000 f24 3103000000000000 f24 c703000000000000 f208 4c6e5b0a454144420000bf0100000000000000000000ffffffffffffffff0108000000000000 f112 f19be4da454144420000bf0100000000000070010000 f16 0208000000000000 f488 57ad6c6e z547 010203")
    if which == 1:
        return String("894844460d0a1a0a030808000000000000000000ffffffffffffffff3c900000000000003000000000000000d5641a3a4f484452020078021200000000 f16 0a0200010000060c000001000158b3000000000000000048 z74 09f8c9854f484452020100010114000002010101f049020000000000ffffffffffffffff030c000110080000010000000000080005070001032b0100000009081500000402000201010104200404100abf0100000000000000b0 z178 9c3f5fd945414844000008200410040a0100000000000000560200000000000002000000000000003c80000000000000f04902000000000004100000000000000702000000000000e1daa888454149420000bf010000000000000008000000000000 f144 3103000000000000 f120 fd543d97454153420000bf01000000000000f0ff0100008020 z61 f32 z1 10000000000000 f32 1e50000000000000 f432 1be5349d z633 010203 z2045 454144420000bf01000000000000f01f020085a31236 f5984 0108000000000000 f2200 d9628a11 z8196 454144420000bf01000000000000f0470200210d7d55 f4056 0208000000000000 f4128 bf707c08 z8196")
    if which == 2:
        return String("894844460d0a1a0a030808000000000000000000ffffffffffffffff961300000000000030000000000000006f251ed04f484452020078021200000000 f16 0a0200010000060c000001000158b3000000000000000048 z74 09f8c9854f484452020100010114000002010101c800000000000000ffffffffffffffff030c000110080000010000000000080005070001032b01000000090b0c0001020101000100010004000000081500000402000201010104200404100abf0100000000000000a0 z162 ad492e734541484400010e200410040a z16 02000000000000006c05000000000000c800000000000000640000000000000007020000000000001622dbe0454149420001bf010000000000000008000000000000090000000000 u3 f8 4903000000000000 f24 z1 10000000000000 f200 6785e774454144420001bf0100000000000030000000 u10 0908000000000000090000000000 u21 46700b7d z737 785e63040000020002785e63020000030003785e63060000040004 z2021 454144420001bf01000000000000b0010000 u19 1208000000000000090000000000 u44 03631cd8")
    if which == 3:
        return String("894844460d0a1a0a030808000000000000000000ffffffffffffffff00180000000000003000000000000000418989074f484452020078021200000000 f16 0a0200010000060c000001000158b3000000000000000048 z74 09f8c9854f48445202010001012400000202010106000000000000000700000000000000 f16 030c000110080000010000000000080005070001032b010000000908170000040200030101010105000800006428bf01000000000000009e z160 2752891e42544844000a000800001800000064280010000000000000030003000000000000005b9e58b1 z1563 010203 z2045 42544c46000a0008 z22 0208000000000000030000000000000002000000000000000108000000000000050000000000000006000000000000002d439fee z1966")
    return String("894844460d0a1a0a030808000000000000000000ffffffffffffffff00180000000000003000000000000000418989074f484452020078021200000000 f16 0a0200010000060c000001000158b3000000000000000048 z74 09f8c9854f48445202010001012400000202010106000000000000000700000000000000 f16 030c000110080000010000000000080005070001032b01000000090b0c000102010100010001000400000008170000040200030101010105000800006428bf01000000000000008e z144 09a2e8fc42544844000b000800001e0000006428001000000000000003000300000000000000e1a66965 z1563 785e63040000020002785e63020000030003785e63060000040004 z2021 42544c46000b000800000000000009 z21 12080000000000000900000000000300000000000000020000000000000009080000000000000900000000000500000000000000060000000000000048f7c850 z1948")


def test_real_chunk_indexes() raises:
    """What h5py wrote into each of `_real_index`'s files, k + 1 as the k-th element written, is read back at its place, and 9
    everywhere else."""
    var counts: List[Int] = [120, 150000, 200, 42, 42]
    # (r, c) of (3, 40): 40 r + c; of (6, 7): 7 r + c
    var places: List[List[Int]] = [[0, 81, 79], [0, 140000, 149999], [0, 30, 199], [0, 41, 23], [0, 41, 23]]
    var path = _base("real-index.h5")
    for which in range(5):  # small-loop(the files)
        mi_write_file(path, _spread(_real_index(which)))
        var got = _x_values(path, counts[which], String("X"))
        var others = 0
        for k in range(counts[which]):  # small-loop(at most 150000 elements)
            if got[k] == Int32(9):
                others += 1
        var file = String("h5py's index file ") + String(which)
        _require(others == counts[which] - 3, file + ": " + String(others) + " elements of the fill value")
        for k in range(3):  # small-loop(the elements written)
            _require(got[places[which][k]] == Int32(k + 1), file + ": element " + String(places[which][k]) + " is "
                + String(k + 1) + ", got " + String(got[places[which][k]]))
    _drop(path)


def _real_summed(deflated: Bool) -> String:
    """Shuffle, then lzf or deflate, then fletcher32, over int32 in chunks of (5, 12)."""
    if deflated:
        return String("894844460d0a1a0a000000000008080004001000000000000000000000000000ffffffffffffffffea0f000000000000ffffffffffffffff0000000000000000600000000000000001000000000000008800000000000000a8020000000000000100010001000000180000000000000011001000000000008800000000000000a8020000000000005452454500000100 f16 z8 300400000000000008 z503 484541500000000058000000000000001000000000000000c80200000000000000000000000000005800000000000000010000000000000048 z63 01000600010000000001000000000000010028000000000001020100000000000a000000000000000c000000000000000a000000000000000c00000000000000030010000100000010080000040000000000200000000000050008000100000002030201000000000b005000010000000103000000000000020008000100010073687566666c6500040000000000000001000800010001006465666c6174650004000000000000000300100000000000666c657463686572333200000000000008001800000000000302037805000000000000050000000c0000000400000000000028 z45 534e4f440100010008000000000000002003 z310 5452454501000200 f16 1d z31 b00f0000000000001d0000000000000005 z23 cd0f000000000000000000000000000005000000000000000c0000000000000004 z2487 785e6360646266616563e7e0e4e26620953d0401000d8d014b17b037eb785e6360646266616563e7e0e4e26620953d0401000d8d014b17b037eb")
    return String("894844460d0a1a0a000000000008080004001000000000000000000000000000ffffffffffffffffe60f000000000000ffffffffffffffff0000000000000000600000000000000001000000000000008800000000000000a8020000000000000100010001000000180000000000000011001000000000008800000000000000a8020000000000005452454500000100 f16 z8 300400000000000008 z503 484541500000000058000000000000001000000000000000c80200000000000000000000000000005800000000000000010000000000000048 z63 01000600010000000001000000000000010028000000000001020100000000000a000000000000000c000000000000000a000000000000000c00000000000000030010000100000010080000040000000000200000000000050008000100000002030201000000000b005800010000000103000000000000020008000100010073687566666c65000400000000000000007d0800010003006c7a6600000000000400000005010000f0000000000000000300100000000000666c657463686572333200000000000008001800000000000302037805000000000000050000000c0000000400000000000020 z37 534e4f440100010008000000000000002003 z310 5452454501000200 f16 1b z31 b00f0000000000001b0000000000000005 z23 cb0f000000000000000000000000000005000000000000000c0000000000000004 z2487 0c000102030405060708090a0b00e0270be0a80001000026c5452a0c000102030405060708090a0b00e0270be0a80001000026c5452a")


def test_real_summed_chunks() raises:
    """h5py's (10, 12) dataset of 0 to 11 in every row, through each of the two pipelines."""
    var path = _base("real-summed.h5")
    for which in range(2):  # small-loop(lzf, deflate)
        mi_write_file(path, _spread(_real_summed(which == 1)))
        var got = _x_values(path, 120, String("X"))
        for k in range(120):  # small-loop(the elements)
            _require(got[k] == Int32(k % 12), "h5py's checked chunks " + String(which) + ": element " + String(k) + " is "
                + String(k % 12) + ", got " + String(got[k]))
    _drop(path)


# ---- what a file says of itself, held before it is used


def test_gcol_held_to_its_bytes() raises:
    """A global heap collection of 40 bytes whose one object has the index 65535, the largest there is: read, and by words that
    are no more than the 40 bytes allow. Then a collection that lies in the object of another, refused."""
    var path = _base("gcol.h5")
    for which in range(2):  # small-loop(the two files)
        var w = _W()
        var entry = _superblock0(w)
        w.pad8()
        var outer = w.at()
        if which == 1:
            w.text("GCOL")
            w.le(1, 4)
            w.le(16 + 16 + 40, 8)
            w.le(1, 2)
            w.le(1, 2)
            w.le(0, 4)
            w.le(40, 8)
        var inner = w.at()
        w.text("GCOL")
        w.le(1, 4)
        w.le(40, 8)
        w.le(65535, 2)
        w.le(1, 2)
        w.le(0, 4)
        w.le(2, 8)
        w.text("hi")
        w.le(0, 6)
        var records = _W()
        records.le(2, 4)
        records.le(inner, 8)
        records.le(65535, 4)
        if which == 1:
            records.le(2, 4)
            records.le(outer, 8)
            records.le(1, 4)
        var d = _dataset1(w, _d1(which + 1), _t_vstr(), records.b)
        var names: List[String] = [String("x")]
        var addrs: List[Int] = [d]
        var root = _group_v1(w, names, addrs)
        w.put(entry + 8, root, 8)
        mi_write_file(path, w.b)
        var f = h5_open(path)
        var o = h5_object(f, h5_path(f, "x"))
        var held = h5_read_data(f, o, "x")
        var said = String("")
        try:
            var text = h5_text_bytes(f, held, o.type_index, 16, 0)
            if which == 0:
                _require(len(text) == 3 and text[0] == 104 and text[1] == 105, "the object 65535 is 'hi'")
        except error:
            said = String(error)
        if which == 0:
            _require(said.byte_length() == 0, "an object of the largest index is read: " + said)
        else:
            _require(said.find("a global heap collection inside the one before it") >= 0, "collections that overlap: '" + said
                + "'")
    _drop(path)


def _nested(levels: Int, links: Int) -> List[UInt8]:
    """`levels` groups one inside the other, each of `links` hard links to the next; the last one empty."""
    var w = _W()
    var entry = _superblock0(w)
    var next = _oh1(w, List[Int](), List[List[UInt8]]())
    for _ in range(levels):  # small-loop(the groups, the inner ones first)
        var kinds = List[Int]()
        var bodies = List[List[UInt8]]()
        for k in range(links):  # small-loop(one group's links)
            kinds.append(0x06)
            bodies.append(_link(String("a") if k == 0 else String("b"), next))
        next = _oh1(w, kinds, bodies)
    w.put(entry + 8, next, 8)
    return _bytes(w^)


def _h5ad_refused(path: String, words: String) raises:
    var said = String("")
    try:
        _ = h5ad_read(path, List[String](), True)
    except error:
        said = String(error)
    _require(said.find(words) >= 0, "read_h5ad says '" + words + "', got '" + said + "'")


def test_h5ad_link_bounds() raises:
    """Groups that would use up the stack, the memory or the time are refused: 70 groups one inside the other; 12 of two links
    each to the next, under a thousand bytes for 2^13 elements; two files whose external links name each other's root."""
    var path = _base("nested.h5ad")
    mi_write_file(path, _nested(70, 1))
    _h5ad_refused(path, "groups one inside the other")
    mi_write_file(path, _nested(12, 2))
    _h5ad_refused(path, "its links lead to more elements than its")
    var other = _base("nested-other.h5ad")
    for which in range(2):  # small-loop(the two files)
        var here = path.copy() if which == 0 else other.copy()
        var there = other.copy() if which == 0 else path.copy()
        var w = _W()
        var entry = _superblock0(w)
        var link = _W()
        link.u8(1)  # version
        link.u8(8)  # the link type is stated
        link.u8(64)  # external
        link.u8(1)
        link.text("x")
        var name = String(there[byte=there.rfind("/") + 1:there.byte_length()])
        link.le(1 + name.byte_length() + 1 + 2, 2)
        link.u8(0)
        link.text(name)
        link.u8(0)
        link.text("/")
        link.u8(0)
        var kinds: List[Int] = [0x06]
        var root = _oh1(w, kinds, _one(link.b))
        w.put(entry + 8, root, 8)
        mi_write_file(here, w.b)
    try:
        _h5ad_refused(path, "is a link back to a group that holds it")
    finally:
        _drop(path)
        _drop(other)


def test_datatype_sizes_held() raises:
    """2^40 strings of 0 bytes, which lie in no bytes of the file, and an enumeration of 1 byte over an integer of 8, whose
    last element would be read 7 bytes past the file, are refused where the datatype is read."""
    var path = _base("types.h5")
    var wide = _W()
    wide.u8(0x18)
    wide.u8(2)
    wide.u8(0)
    wide.u8(0)
    wide.le(1, 4)
    wide.raw(_t_int(8, True))
    wide.text("FALSE")
    wide.le(0, 3)
    wide.text("TRUE")
    wide.le(0, 4)
    wide.le(0, 8)
    wide.le(1, 8)
    for which in range(2):  # small-loop(the two datatypes)
        var w = _W()
        var entry = _superblock0(w)
        var data: List[UInt8] = [1]
        var d = 0
        if which == 0:
            d = _dataset1(w, _d1(1 << 40), _t_str(0), data)
        else:
            d = _dataset1(w, _d1(1), wide.b, data)
        var names: List[String] = [String("x")]
        var addrs: List[Int] = [d]
        var root = _group_v1(w, names, addrs)
        w.put(entry + 8, root, 8)
        mi_write_file(path, w.b)
        var words = String("a datatype of 0 bytes") if which == 0 else String("an enumeration of 1 bytes over a base of 8")
        _require(_raises_with(path, "x", words), "refused: " + words)
    _drop(path)


def _heap_id_record(mut w: _W, offset: Int, length: Int):
    """A link name index record (type 5): the name's hash (not read), then the 5-byte managed heap ID (version 0,
    managed; offset in 2 bytes, length in 2 bytes: the heap below has max heap size 2**16, max direct block 512)."""
    w.le(0, 4)
    w.u8(0)
    w.le(offset, 2)
    w.le(length, 2)


def _dense_group(mut w: _W, names: List[String], addrs: List[Int], two_levels: Bool) -> Int:
    """A new-style group whose links are dense (link info message 0x02): a fractal heap ("FRHP": heap IDs of 5
    bytes, direct blocks checksummed (flags bit 1), table width 4, starting and maximum direct block 512 bytes,
    maximum heap size 2**16, the root a direct block) holding each link message in its root direct block ("FHDB":
    signature, version, heap header address, block offset, checksum summed as zeros, then the objects), and the link
    name index ("BTHD" type 5, records of 9 bytes): one leaf (node size 512) or, `two_levels`, a root internal node
    holding record 2 over two leaves holding records 0, 1 and 3, 4 (node size 37: 3 records a leaf, 1 an internal
    node, child pointers of an address and a 1-byte count). Its object header's address."""
    var n = len(names)
    w.pad8()
    var frhp = w.at()
    w.text("FRHP")
    w.u8(0)
    w.le(5, 2)  # heap ID length
    w.le(0, 2)  # I/O filters' encoded length
    w.u8(2)  # flags: direct blocks checksummed
    w.le(256, 4)  # maximum managed object size
    w.le(0, 8)  # next huge object ID
    w.undef()  # huge objects' B-tree
    w.le(0, 8)  # free space in managed blocks
    w.undef()  # free-space manager
    w.le(512, 8)  # managed space
    w.le(512, 8)  # allocated managed space
    w.le(0, 8)  # direct block allocation iterator
    w.le(n, 8)  # managed objects
    w.le(0, 8)  # huge objects' size
    w.le(0, 8)  # huge objects
    w.le(0, 8)  # tiny objects' size
    w.le(0, 8)  # tiny objects
    w.le(4, 2)  # table width
    w.le(512, 8)  # starting block size
    w.le(512, 8)  # maximum direct block size
    w.le(16, 2)  # maximum heap size (bits)
    w.le(1, 2)  # starting rows of the root indirect block
    var root_word = w.at()
    w.le(0, 8)  # the root block (below)
    w.le(0, 2)  # current rows: the root is a direct block
    w.le(0, 4)  # checksum
    var dblock = w.at()
    w.text("FHDB")
    w.u8(0)
    w.le(frhp, 8)
    w.le(0, 2)  # block offset
    w.le(0, 4)  # checksum (summed as zeros)
    var offs = List[Int]()
    var lens = List[Int]()
    for k in range(n):  # small-loop(the links)
        var body = _link(names[k], addrs[k])
        offs.append(w.at() - dblock)
        lens.append(len(body))
        w.raw(body)
    w.zeros(dblock + 512 - w.at())
    var dsum = Int(h5_lookup3(Int(w.b.unsafe_ptr()) + dblock, 512, 15))
    w.put(dblock + 15, dsum, 4)
    w.put(root_word, dblock, 8)
    _seal(w, frhp, 22 + 12 * 8 + 3 * 8)
    var root_node = 0
    var node_size = 512
    var depth = 0
    var root_records = n
    if not two_levels:
        root_node = w.at()
        w.text("BTLF")
        w.u8(0)
        w.u8(5)
        for k in range(n):  # small-loop(the records)
            _heap_id_record(w, offs[k], lens[k])
        w.le(0, 4)
        _seal(w, root_node, 6 + 9 * n)
    else:
        node_size = 37
        depth = 1
        root_records = 1
        var leaves = List[Int]()
        for half in range(2):  # small-loop(the two leaves: records 0, 1 and 3, 4)
            var leaf = w.at()
            w.text("BTLF")
            w.u8(0)
            w.u8(5)
            for j in range(2):  # small-loop(a leaf's records)
                var k = 3 * half + j
                _heap_id_record(w, offs[k], lens[k])
            w.le(0, 4)
            _seal(w, leaf, 6 + 9 * 2)
            leaves.append(leaf)
        root_node = w.at()
        w.text("BTIN")
        w.u8(0)
        w.u8(5)
        _heap_id_record(w, offs[2], lens[2])
        for c in range(2):  # small-loop(the children: address, then their record count in 1 byte)
            w.le(leaves[c], 8)
            w.u8(2)
        w.le(0, 4)
        _seal(w, root_node, 6 + 9 + 2 * 9)
    var bthd = w.at()
    w.text("BTHD")
    w.u8(0)
    w.u8(5)
    w.le(node_size, 4)
    w.le(9, 2)  # record size
    w.le(depth, 2)
    w.u8(100)
    w.u8(40)
    w.le(root_node, 8)
    w.le(root_records, 2)
    w.le(n, 8)  # total records
    w.le(0, 4)
    _seal(w, bthd, 18 + 8 + 8)
    var info = _W()
    info.u8(0)  # version
    info.u8(0)  # flags: no creation order
    info.le(frhp, 8)
    info.le(bthd, 8)
    var kinds: List[Int] = [0x02]
    return _ohdr(w, kinds, _one(info.b))


def _dense_check(two_levels: Bool) raises:
    var w = _W()
    var root_word = _superblock2(w)
    # five scalar datasets, linked in a heap order that is not their name order
    var names: List[String] = [String("c"), String("a"), String("e"), String("b"), String("d")]
    var values: List[Int] = [3, 1, 5, 2, 4]
    var addrs = List[Int]()
    for k in range(5):  # small-loop(the members)
        addrs.append(_scalar_i32(w, values[k]))
    var root = _dense_group(w, names, addrs, two_levels)
    w.put(root_word, root, 8)
    _seal(w, 0, 44)
    var path = _base("dense.h5")
    mi_write_file(path, w.b)
    var f = h5_open(path)
    var links = h5_links(f, h5_root(f))
    var sorted_names: List[String] = [String("a"), String("b"), String("c"), String("d"), String("e")]
    var sorted_at: List[Int] = [addrs[1], addrs[3], addrs[0], addrs[4], addrs[2]]
    _require(len(links) == 5, "five dense links, got " + String(len(links)))
    for k in range(5):  # small-loop(the links in name order)
        _require(links[k].name == sorted_names[k] and links[k].addr == sorted_at[k], "dense link " + String(k)
            + " is '" + sorted_names[k] + "'")
    var o = h5_object(f, h5_path(f, "d"))
    var d = h5_read_data(f, o, "d")
    var v = h5_f64_values(f, d, o.type_index)
    _require(len(v) == 1 and v[0] == 4.0, "the dataset 'd' through the dense links")
    _drop(path)
    # a changed link name byte inside the direct block: its checksum no longer matches
    var dblock_name = -1
    for k in range(len(w.b) - 3):  # small-loop(the file's bytes: find the direct block's signature)
        if w.b[k] == 70 and w.b[k + 1] == 72 and w.b[k + 2] == 68 and w.b[k + 3] == 66:
            dblock_name = k + 19 + 3  # the first link message's name byte (header 19 bytes, link prefix 3)
            break
    w.b[dblock_name] = 122
    var bad = _base("dense-bad.h5")
    mi_write_file(bad, w.b)
    _require(_raises_with(bad, "d", "metadata checksum does not match"), "a changed direct block is refused")
    _drop(bad)


def test_dense_links() raises:
    """Dense links: a fractal heap root direct block and a one-leaf link name index."""
    _dense_check(False)


def test_btree2_two_levels() raises:
    """Dense links through a version 2 B-tree of depth 1 (a root internal node over two leaves)."""
    _dense_check(True)


def test_group_btree_cycle() raises:
    """A symbol-table group whose B-tree node names itself as its child: refused, never walked forever."""
    var w = _W()
    var entry = _superblock0(w)
    w.pad8()
    var heap = w.at()
    w.text("HEAP")
    w.u8(0)
    w.le(0, 3)
    w.le(8, 8)
    w.undef()
    w.le(heap + 32, 8)
    w.zeros(8)
    var tree = w.at()
    w.text("TREE")
    w.u8(0)  # group nodes
    w.u8(1)  # level 1
    w.le(1, 2)
    w.undef()
    w.undef()
    w.le(0, 8)
    w.le(tree, 8)  # its own child
    w.le(0, 8)
    var body = _W()
    body.le(tree, 8)
    body.le(heap, 8)
    var kinds: List[Int] = [0x11]
    var root = _oh1(w, kinds, _one(body.b))
    w.put(entry + 8, root, 8)
    var path = _base("cycle.h5")
    mi_write_file(path, w.b)
    var f = h5_open(path)
    var refused = False
    try:
        _ = h5_links(f, h5_root(f))
    except error:
        refused = String(error).find("reached twice") >= 0
    _require(refused, "a group B-tree node that is its own child is refused")
    _drop(path)


def test_superblock2_checksum() raises:
    """A version 2 superblock whose end-of-file word changed after it was sealed: its checksum is refused."""
    var w = _W()
    var root_word = _superblock2(w)
    var root = _scalar_i32(w, 7)
    w.put(root_word, root, 8)
    _seal(w, 0, 44)
    w.b[28] = 1  # the end-of-file address word
    var path = _base("sb2-bad.h5")
    mi_write_file(path, w.b)
    var refused = False
    try:
        _ = h5_open(path)
    except error:
        refused = String(error).find("the superblock's metadata checksum does not match") >= 0
    _require(refused, "a changed superblock is refused by its checksum")
    _drop(path)


def test_h5ad_keys_one_str() raises:
    """read_h5ad(keys="X"): one key given as a plain str (a TEXT value: its bytes, no item count) is the list of that
    one key; a list of two keeps both; an empty list is no keys. (Was: one str read as no keys at all.)"""
    var one: List[UInt8] = [UInt8(ord("X"))]
    var got = h5ad_entry_keys(Int(one.unsafe_ptr()), 1, 0)
    _require(len(got) == 1 and got[0] == "X", "one str key is a list of one: got " + String(len(got)))
    var two: List[UInt8] = [UInt8(ord("X")), UInt8(31), UInt8(ord("o")), UInt8(ord("b")), UInt8(ord("s"))]
    var both = h5ad_entry_keys(Int(two.unsafe_ptr()), 5, 2)
    _require(len(both) == 2 and both[0] == "X" and both[1] == "obs", "two keys")
    var none = h5ad_entry_keys(Int(one.unsafe_ptr()), 0, 0)
    _require(len(none) == 0, "an empty list is no keys")
    _ = one^
    _ = two^


def test_h5ad_container() raises:
    """lane w630 (task L7): `_anndata`'s file read into the native container (formats/single_cell_data.mojo
    scd_from_h5ad, the body read_h5ad runs): every part MOVED from the read by position, in its slot and key, with the
    values the builder wrote (X CSR data [1, 2, 3], indices [0, 1, 1] int32, indptr int64, shape (3, 2); obs's index
    c0, c1, c2; cell_type's codes [0, 1, 0] with categories B, T, unordered; var's index g0, g1; uns n = 5), the shape
    rule's n_obs 3 / n_vars 2, the keys of obs ('' then cell_type), the description the planner reads, and a get that
    takes a part (moved: the element leaves) next to one that copies."""
    var path = _base("container.h5ad")
    _anndata(path)
    try:
        var s = scd_from_h5ad(h5ad_read(path, List[String](), True))
        _require(s.n_obs == 3 and s.n_vars == 2, "n_obs 3 and n_vars 2 from X, obs and var")
        var x = _find(s, SCD_SLOT_X, String(""))
        _require(x >= 0 and scd_kind_word(s.elements[x].kind) == "csr_matrix", "X is a csr_matrix")
        _require(len(s.elements[x].shape) == 2 and s.elements[x].shape[0] == 3 and s.elements[x].shape[1] == 2,
                 "X's shape (3, 2)")
        ref xd = s.elements[x].data.field
        var xdp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(xd.data.unsafe_ptr()))
        _require(xd.dtype == FN_F32 and xd.rows == 3 and xdp[0] == 1.0 and xdp[1] == 2.0 and xdp[2] == 3.0,
                 "X's data [1, 2, 3] float32, owned (moved from the read)")
        _require(s.elements[x].data.lent == 0 and s.elements[x].indices.field.dtype == FN_I32
                 and s.elements[x].indptr.field.dtype == FN_I64, "owned, indices int32 and indptr int64 as stored")
        var oi = _find(s, SCD_SLOT_OBS, String(""))
        var oiw: List[UInt8] = [99, 48, 0, 99, 49, 0, 99, 50, 0]
        ref ix = s.elements[oi].data.field
        _require(oi >= 0 and ix.dtype == FN_TEXT and ix.rows == 3 and len(ix.data) == len(oiw), "obs's index: 3 names")
        for k in range(len(oiw)):  # small-loop(the text bytes)
            _require(ix.data[k] == oiw[k], "obs's index c0, c1, c2")
        var ct = _find(s, SCD_SLOT_OBS, String("cell_type"))
        _require(ct >= 0 and scd_kind_word(s.elements[ct].kind) == "categorical" and not s.elements[ct].ordered,
                 "obs['cell_type'] an unordered categorical")
        ref codes = s.elements[ct].data.field
        _require(codes.dtype == MEMBER_I8 and codes.rows == 3 and codes.data[0] == 0 and codes.data[1] == 1
                 and codes.data[2] == 0, "codes [0, 1, 0] int8 as stored")
        ref cats = s.elements[ct].categories.field
        _require(cats.dtype == FN_TEXT and cats.rows == 2 and cats.data[0] == 66 and cats.data[2] == 84,
                 "categories 'B', 'T'")
        var n = _find(s, SCD_SLOT_UNS, String("n"))
        ref un = s.elements[n].data.field
        _require(n >= 0 and un.rank == 0 and MutPointer[Int64, MutUntrackedOrigin](
            unsafe_from_address=Int(un.data.unsafe_ptr()))[] == 5, "uns n = 5")
        var ok = scd_keys(s, SCD_SLOT_OBS)
        _require(len(ok) == 2 and ok[0] == "" and ok[1] == "cell_type", "keys('obs'): '' then cell_type")
        var vk = scd_keys(s, SCD_SLOT_VAR)
        _require(len(vk) == 1 and vk[0] == "", "keys('var'): its index only")
        # the description single_cell_plan reads (the Python adapter's anndata module, `_describe`'s words, made by the core)
        var d = scd_describe(s, String("anndata"), List[String]())
        var text = String(StringSlice(unsafe_from_utf8=Span(d)))
        _require(text.find("\"cell_type\": true") >= 0 and text.find("\"n\": true") >= 0 and text.find("\"uns\"") >= 0,
                 "describe: obs's cell_type categorical, uns's n a top-level entry that is no dict (true)")
        # get: a copy keeps the element; take moves the part out (no copy) and the element leaves
        var copied = _read_out(s.elements[ct].data, String("data"), False)
        _require(copied.rows == 3 and s.elements[ct].data.present, "a copy leaves the part in the container")
        var taken = _read_out(s.elements[ct].data, String("data"), True)
        _require(taken.rows == 3 and not s.elements[ct].data.present, "take moves the part out")
    finally:
        _drop(path)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
