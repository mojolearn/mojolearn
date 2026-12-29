# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SAFE INPUT, the data-file readers (lane w462, 2026-12-17): a small valid input of every reader the lane touched is
built byte by byte here and still reads; then every damaged copy of it (checks/native_tests/damaged_bytes.mojo) is given
to the reader, which answers or raises, never crashes; then one hand-made input per gap the lane fixed, asserting its
refusal (or, for the empty AFNI dataset, its answer).

The readers: NIfTI (formats_nifti `nifti_parse`, then the volume and its voxels), DICOM (formats_dicom `dicom_parse`:
an RLE Lossless file with nested undefined-length sequences, its frame decoded), lossless JPEG (jpeg_frames
`jpeg_decode_frame`), the SPM `.mat` file (formats_analyze `_mat_find`: a compressed MATLAB v5 matrix), AFNI
(formats_afni `afni_open`: a scaled sub-brick, read through the planes body) and the write functions' like field
(formats_entry `_like_of`, then formats_scale `mi_label_layout`).

The hand cases: 200 000 nested undefined-length DICOM sequences (was one recursion per level: the stack overflowed);
an RLE frame of 78 bytes for a 4096 x 4096 image (was a 32 MB buffer allocated, 17 GB at 65535 x 65535); a lossless
JPEG frame with its one component in two scans (was decoded twice, once per SOS a file repeats); a MATLAB compressed
element inside a compressed element (was one recursion per level, without end for a deflate stream that inflates to
itself); an AFNI dataset with an axis of 0 and 2**31 - 1 sub-bricks (was a 2**62-entry plane table); a like field whose
order names axis 5, and one that names an axis twice (was a write past the three-entry volume).
Not here (they need hdf5_check.mojo's HDF5 writer): the MINC2 `dimorder` shorter than the image (hdf5_check
test_minc2_dimorder_short) and the deflated chunk held to its ratio (hdf5_check test_chunk_ratio_refused).

Fault arms (tools/identity_lanes/native_faults.checks): medimg/sabotage/safe_mat_nested.patch (depth),
safe_dicom_frame_ratio.patch (allocation), safe_like_order.patch (index range), safe_jpeg_scan_once.patch (repeated
work); each fails test_hand_cases. Host only; the cases run over the host cores (`check_cases`), each on its own file.
"""
from std.testing import TestSuite
from std.os import getenv, remove
from std.ffi import external_call
from std.memory import bitcast
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.damaged_bytes import damaged_cases
from formats.formats_io import (
    MiVolume, mi_write_file, mi_put_u16, mi_put_u32, mi_put_u64, mi_put_f32, mi_append_u16, mi_append_u32,
    mi_text_bytes, mi_deflate,
)
from formats.formats_nifti import nifti_parse, nifti_volume, nifti_fill
from formats.formats_dicom import dicom_parse
from formats.jpeg_frames import jpeg_decode_frame
from formats.formats_analyze import _mat_find
from formats.formats_afni import afni_open
from checks.native_tests.packed_real_files import (
    real_zstd_text, real_zstd_streams, real_zstd_frames, real_zstd_blocks, real_zstd_dictionary, real_compress_wide,
    real_compress_clear, real_cdf5,
)
from formats.netcdf_read import nc_from_bytes, nc_runs, nc_gathered
from formats.compress_read import lzw_unpacked
from formats.lzf import LzfBytes, lzf_decoded
from formats.zstd_read import zstd_unpacked, xxh64
from formats.formats_entry import _like_bytes, _like_of
from formats.formats_scale import mi_label_layout

comptime _CASES = 64  # damaged copies per reader
comptime _READERS = 6


def _base(name: String) -> String:
    return (getenv("TMPDIR", "/tmp") + "/mojolearn-check-safe-formats-"
            + String(Int(external_call["getpid", Int32]())) + "-" + name)


def _drop(path: String):
    try:
        remove(path)
    except:
        pass


def _put_text(mut b: List[UInt8], text: String):
    var t = text.as_bytes()
    for k in range(len(t)):
        b.append(t[k])


def _append(mut b: List[UInt8], tail: List[UInt8]):
    for k in range(len(tail)):
        b.append(tail[k])


# ---- NIfTI: a 2 x 3 x 2 int16 volume, voxel k = k


def _nifti_fixture() -> List[UInt8]:
    var b = List[UInt8](length=352, fill=UInt8(0))
    mi_put_u32(b, 0, 348, False)
    mi_put_u16(b, 40, 3, False)
    mi_put_u16(b, 42, 2, False)
    mi_put_u16(b, 44, 3, False)
    mi_put_u16(b, 46, 2, False)
    mi_put_u16(b, 70, 4, False)  # int16
    mi_put_u16(b, 72, 16, False)
    for k in range(8):
        mi_put_f32(b, 76 + 4 * k, 1.0, False)
    mi_put_f32(b, 108, 352.0, False)
    b[344] = 110  # "n+1"
    b[345] = 43
    b[346] = 49
    for k in range(12):
        mi_append_u16(b, k)
    return b^


def _nifti_read(bytes: List[UInt8]) raises -> Int:
    """The voxels' sum (int64 words of the mask read along axis 2)."""
    var f = nifti_parse(String("check.nii"), bytes.copy(), False, String(""))
    var v = nifti_volume(f, 2, False)
    var out = List[UInt8](length=max(v.count(), 1) * 8, fill=UInt8(0))
    nifti_fill(f, v, Int(out.unsafe_ptr()))
    var words = out.unsafe_ptr().unsafe_bitcast[Int64]()
    var total = 0
    for k in range(v.count()):
        total += Int(words[k])
    _ = len(out)
    return total


# ---- DICOM: Explicit VR Little Endian elements


def _elem(mut b: List[UInt8], group: Int, element: Int, vr: String, var value: List[UInt8]):
    """An explicit VR little-endian element of defined length (its value padded to even with a NUL)."""
    if len(value) % 2 == 1:
        value.append(UInt8(0))
    mi_append_u16(b, group)
    mi_append_u16(b, element)
    _put_text(b, vr)
    if vr == "OB" or vr == "SQ":
        mi_append_u16(b, 0)
        mi_append_u32(b, len(value))
    else:
        mi_append_u16(b, len(value))
    _append(b, value)


def _open_value(mut b: List[UInt8], group: Int, element: Int, vr: String):
    """An explicit VR element of undefined length (a sequence or encapsulated pixel data)."""
    mi_append_u16(b, group)
    mi_append_u16(b, element)
    _put_text(b, vr)
    mi_append_u16(b, 0)
    mi_append_u32(b, 0xFFFFFFFF)


def _item(mut b: List[UInt8], element: Int, length: Int):
    """An item tag (FFFE, element): E000 an item, E00D its end, E0DD a sequence's end."""
    mi_append_u16(b, 0xFFFE)
    mi_append_u16(b, element)
    mi_append_u32(b, length)


def _us(v: Int) -> List[UInt8]:
    var b = List[UInt8]()
    mi_append_u16(b, v)
    return b^


def _dicom_head(ts: String) -> List[UInt8]:
    var b = List[UInt8](length=128, fill=UInt8(0))
    _put_text(b, "DICM")
    _elem(b, 0x0002, 0x0010, "UI", mi_text_bytes(ts))
    return b^


def _rle_frame() -> List[UInt8]:
    """Six 16-bit pixels 256 k + 10 + k: two PackBits segments (high bytes, then low bytes), one literal run each."""
    var b = List[UInt8](length=64, fill=UInt8(0))
    mi_put_u32(b, 0, 2, False)
    mi_put_u32(b, 4, 64, False)
    mi_put_u32(b, 8, 71, False)
    for s in range(2):
        b.append(UInt8(5))
        for k in range(6):
            b.append(UInt8(k) if s == 0 else UInt8(10 + k))
    return b^


def _rle_fixture(rows: Int, cols: Int) -> List[UInt8]:
    var b = _dicom_head(String("1.2.840.10008.1.2.5"))
    # a sequence of undefined length whose item holds an element and a second sequence
    _open_value(b, 0x0008, 0x1115, "SQ")
    _item(b, 0xE000, 0xFFFFFFFF)
    _elem(b, 0x0008, 0x1150, "UI", mi_text_bytes(String("1.2")))
    _open_value(b, 0x0008, 0x114A, "SQ")
    _item(b, 0xE000, 0)
    _item(b, 0xE0DD, 0)
    _item(b, 0xE00D, 0)
    _item(b, 0xE0DD, 0)
    _elem(b, 0x0028, 0x0002, "US", _us(1))
    _elem(b, 0x0028, 0x0010, "US", _us(rows))
    _elem(b, 0x0028, 0x0011, "US", _us(cols))
    _elem(b, 0x0028, 0x0100, "US", _us(16))
    _elem(b, 0x0028, 0x0103, "US", _us(0))
    _open_value(b, 0x7FE0, 0x0010, "OB")
    _item(b, 0xE000, 0)  # an empty Basic Offset Table
    var frame = _rle_frame()
    _item(b, 0xE000, len(frame))
    _append(b, frame)
    _item(b, 0xE0DD, 0)
    return b^


def _deep_fixture(levels: Int) -> List[UInt8]:
    """`levels` nested sequences of undefined length, none closed."""
    var b = _dicom_head(String("1.2.840.10008.1.2.1"))
    for _ in range(levels):
        _open_value(b, 0x0008, 0x1115, "SQ")
        _item(b, 0xE000, 0xFFFFFFFF)
    return b^


def _dicom_read(bytes: List[UInt8], name: String) raises -> List[UInt8]:
    """The file's decoded pixels (written to its own file first)."""
    var path = _base(name + ".dcm")
    mi_write_file(path, bytes)
    try:
        var f = dicom_parse(path, True)
        _drop(path)
        return f.pixels.copy()
    except error:
        _drop(path)
        raise error


# ---- lossless JPEG: one 8-bit sample, its Huffman table one code (SSSS 0), `scans` scans of the one component


def _jpeg_fixture(scans: Int) -> List[UInt8]:
    var b: List[UInt8] = [0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00,
                          0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01]
    for _ in range(16):  # the other fifteen code-length counts, then the one value
        b.append(UInt8(0))
    for _ in range(scans):
        var sos: List[UInt8] = [0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00]
        _append(b, sos)
    b.append(UInt8(0xFF))
    b.append(UInt8(0xD9))
    return b^


def _jpeg_read(bytes: List[UInt8]) raises -> Int:
    var dst = List[UInt8](length=16, fill=UInt8(0))
    jpeg_decode_frame(Int(bytes.unsafe_ptr()), len(bytes), 1, 1, 1, 1, String("MONOCHROME2"), Int(dst.unsafe_ptr()),
                      String("check.jpg"))
    _ = len(bytes)
    return Int(dst[0])


# ---- the SPM .mat file: MATLAB v5, a compressed miMATRIX "mat" of 4 x 4 doubles 0 .. 15 (column-major)


def _tag(mut b: List[UInt8], kind: Int, count: Int):
    mi_append_u32(b, kind)
    mi_append_u32(b, count)


def _mat_header() -> List[UInt8]:
    var b = List[UInt8](length=128, fill=UInt8(32))
    b[124] = 0  # version 0x0100, little-endian ("IM")
    b[125] = 1
    b[126] = 73
    b[127] = 77
    return b^


def _mat_matrix() -> List[UInt8]:
    var body = List[UInt8]()
    _tag(body, 6, 8)  # array flags: class double
    mi_append_u32(body, 6)
    mi_append_u32(body, 0)
    _tag(body, 5, 8)  # dimensions 4 x 4
    mi_append_u32(body, 4)
    mi_append_u32(body, 4)
    mi_append_u32(body, 1 | (3 << 16))  # the name: a small data element of three bytes
    _put_text(body, "mat")
    body.append(UInt8(0))
    _tag(body, 9, 128)
    for k in range(16):
        var word = bitcast[DType.uint64](Float64(k))
        for j in range(8):
            body.append(UInt8((word >> UInt64(8 * j)) & 255))
    var out = List[UInt8]()
    _tag(out, 14, len(body))
    _append(out, body)
    return out^


def _compressed(inner: List[UInt8]) raises -> List[UInt8]:
    var z = mi_deflate(inner, 15, -1)
    var out = List[UInt8]()
    _tag(out, 15, len(z))
    _append(out, z)
    return out^


def _mat_fixture(nested: Bool) raises -> List[UInt8]:
    var b = _mat_header()
    var element = _compressed(_mat_matrix())
    if nested:
        var twice = _compressed(element)
        element = twice^
    _append(b, element)
    return b^


def _mat_read(bytes: List[UInt8]) raises -> Float64:
    var found = _mat_find(bytes, String("mat"), String("check.mat"))
    var total = 0.0
    for k in range(len(found.values)):
        total += found.values[k]
    return total


# ---- AFNI: a HEAD file's attributes (blank-line separated) and its BRIK


def _attr(kind: String, name: String, values: String) -> String:
    return "type = " + kind + "-attribute\nname = " + name + "\ncount = 1\n" + values


def _afni_head(dims: String, rank: String) -> List[UInt8]:
    var text = (_attr("string", "BYTEORDER_STRING", "'LSB_FIRST~") + "\n\n" + _attr("integer", "BRICK_TYPES", "1")
                + "\n\n" + _attr("integer", "DATASET_RANK", rank) + "\n\n"
                + _attr("integer", "DATASET_DIMENSIONS", dims) + "\n\n" + _attr("float", "DELTA", "1.0 1.0 1.0")
                + "\n\n" + _attr("float", "IJK_TO_DICOM_REAL", "1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0 0.0")
                + "\n\n" + _attr("float", "BRICK_FLOAT_FACS", "2.0"))
    return mi_text_bytes(text)


def _afni_brik() -> List[UInt8]:
    var b = List[UInt8]()
    for k in range(4):
        mi_append_u16(b, k)
    return b^


def _afni_read(head: List[UInt8], brik: List[UInt8], name: String) raises -> Float64:
    """The image's float32 voxels summed (read along axis 2), or -1 for an empty dataset (its planes checked empty)."""
    var stem = _base(name)
    var head_path = stem + "+orig.HEAD"
    var brik_path = stem + "+orig.BRIK"
    mi_write_file(head_path, head)
    mi_write_file(brik_path, brik)
    try:
        var f = afni_open(head_path)
        _drop(head_path)
        _drop(brik_path)
        if f.voxel_count() == 0:
            require(len(f.planes) == 0, "an empty AFNI dataset builds no plane table")
            return -1.0
        var v = nifti_volume(f, 2, True)
        var out = List[UInt8](length=max(v.count(), 1) * 8, fill=UInt8(0))
        nifti_fill(f, v, Int(out.unsafe_ptr()))
        var words = out.unsafe_ptr().unsafe_bitcast[Float32]()
        var total = 0.0
        for k in range(v.count()):
            total += Float64(words[k])
        _ = len(out)
        return total
    except error:
        _drop(head_path)
        _drop(brik_path)
        raise error


# ---- the like field of a write (a read's `geometry`)


def _like_fixture() -> List[UInt8]:
    var v = MiVolume(String("nifti"))
    v.order = [2, 0, 1]
    v.voxel_shape = [3, 2, 2]
    v.spacing = [1.0, 1.0, 1.0]
    return _like_bytes(v)


def _like_read(bytes: List[UInt8]) raises -> Int:
    var like = _like_of(Int(bytes.unsafe_ptr()), len(bytes), String("write_nifti"))
    _ = len(bytes)
    var dims: List[Int] = [2, 3, 2]
    var lay = mi_label_layout(dims, like.order, like.voxel_shape)
    return lay.count


# ---- the rows


def _valid(which: Int) raises:
    if which == 0:
        require(_nifti_read(_nifti_fixture()) == 66, "NIfTI: the twelve voxels 0 .. 11")
    elif which == 1:
        var pixels = _dicom_read(_rle_fixture(2, 3), String("valid-rle"))
        require(len(pixels) == 12, "DICOM RLE: twelve bytes decoded")
        for k in range(6):
            require(Int(pixels[2 * k]) == 10 + k and Int(pixels[2 * k + 1]) == k, "DICOM RLE: pixel " + String(k))
    elif which == 2:
        require(_jpeg_read(_jpeg_fixture(1)) == 128, "lossless JPEG: the first sample is 2^(P - 1)")
    elif which == 3:
        require(_mat_read(_mat_fixture(False)) == 120.0, "the .mat matrix 0 .. 15")
    elif which == 4:
        require(_afni_read(_afni_head(String("2 2 1"), String("3 1")), _afni_brik(), String("valid")) == 12.0,
                "AFNI: four voxels 0 .. 3 scaled by 2")
    else:
        require(_like_read(_like_fixture()) == 12, "the like field: a (3, 2, 2) volume")


def _damaged(unit: Int) raises:
    """Damaged copy `unit % _CASES` of reader `unit // _CASES`'s valid input: an answer or a refusal."""
    var reader = unit // _CASES
    var k = unit % _CASES
    var name = String("damaged-") + String(unit)
    if reader == 0:
        var bad =damaged_cases(_nifti_fixture(), 462, _CASES)[k].copy()
        try:
            _ = _nifti_read(bad)
        except:
            pass
    elif reader == 1:
        var bad =damaged_cases(_rle_fixture(2, 3), 462, _CASES)[k].copy()
        try:
            _ = _dicom_read(bad,name)
        except:
            pass
    elif reader == 2:
        var bad =damaged_cases(_jpeg_fixture(1), 462, _CASES)[k].copy()
        if len(bad) == 0:
            return
        try:
            _ = _jpeg_read(bad)
        except:
            pass
    elif reader == 3:
        var bad =damaged_cases(_mat_fixture(False), 462, _CASES)[k].copy()
        try:
            _ = _mat_read(bad)
        except:
            pass
    elif reader == 4:
        var bad =damaged_cases(_afni_head(String("2 2 1"), String("3 1")), 462, _CASES)[k].copy()
        try:
            _ = _afni_read(bad,_afni_brik(), name)
        except:
            pass
    else:
        var bad =damaged_cases(_like_fixture(), 462, _CASES)[k].copy()
        if len(bad) == 0:
            return
        try:
            _ = _like_read(bad)
        except:
            pass


def _said(text: String, error: Error) -> Bool:
    return String(error).find(text) >= 0


def _hand(which: Int) raises:
    if which == 0:
        try:
            _ = _dicom_read(_deep_fixture(200000), String("deep"))
            require(False, "200 000 unclosed nested sequences were read")
        except error:
            require(_said("ends inside", error), "deep nesting: " + String(error))
    elif which == 1:
        try:
            _ = _dicom_read(_rle_fixture(4096, 4096), String("ratio"))
            require(False, "a 78-byte RLE frame was read as a 4096 x 4096 image")
        except error:
            require(_said("cannot hold", error), "RLE ratio: " + String(error))
    elif which == 2:
        try:
            _ = _jpeg_read(_jpeg_fixture(2))
            require(False, "a lossless JPEG component in two scans was decoded")
        except error:
            require(_said("more than one scan", error), "JPEG scans: " + String(error))
    elif which == 3:
        try:
            _ = _mat_read(_mat_fixture(True))
            require(False, "a compressed element inside a compressed element was read")
        except error:
            require(_said("inside a compressed element", error), "MAT nesting: " + String(error))
    elif which == 4:
        var empty = List[UInt8]()
        require(_afni_read(_afni_head(String("0 2147483647 2147483647"), String("3 2147483647")), empty,
                           String("empty")) == -1.0, "an AFNI dataset with an axis of 0 reads as empty")
    else:
        var blob = _like_fixture()
        if which == 5:
            mi_put_u64(blob, 56 + 8, UInt64(5), False)  # order (2, 5, 1)
        else:
            mi_put_u64(blob, 56 + 8, UInt64(2), False)  # order (2, 2, 1)
        try:
            # the admission alone (mi_label_layout of such an order would write past its volume)
            _ = _like_of(Int(blob.unsafe_ptr()), len(blob), String("write_nifti"))
            _ = len(blob)
            require(False, "a like field whose order is not a permutation of 0, 1, 2 was taken")
        except error:
            require(_said("like is the MedicalImage", error), "like order: " + String(error))


def test_valid_inputs() raises:
    check_cases("safe input: the valid inputs read", 6, _valid)


def test_damaged_inputs() raises:
    check_cases("safe input: damaged inputs answer or raise", _READERS * _CASES, _damaged)


def test_hand_cases() raises:
    check_cases("safe input: one hand-made case per gap fixed", 7, _hand)


def _packed(which: Int) -> List[UInt8]:
    """The hand-written packed texts of core/schema/verify_lanes.d/file_formats_w1093.json, whose notes work them out: the zstd
    frame, the `.Z` file and the lzf chunk."""
    if which == 0:
        var zstd: List[UInt8] = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x10, 0x65, 0x00, 0x00, 0x72, 0x00, 0x01, 0x81, 0x21, 0xDC, 0x08,
            0x01, 0x00, 0x17, 0x8E, 0x08]
        return zstd^
    if which == 1:
        var lzw: List[UInt8] = [0x1F, 0x9D, 0x90, 0x01, 0x04, 0x04, 0x1C, 0x38, 0x00, 0x20, 0x00, 0x00, 0x05, 0x00]
        return lzw^
    var lzf: List[UInt8] = [0x02, 0x01, 0x02, 0x03, 0xE0, 0x01, 0x02, 0x00, 0x04]
    return lzf^


def _unpacked(which: Int, var bytes: List[UInt8]) raises -> List[UInt8]:
    if which == 0:
        return zstd_unpacked(bytes, String("check.zst"))
    if which == 1:
        return lzw_unpacked(bytes, String("check.Z"))
    var text = List[UInt8](length=14, fill=UInt8(0))
    var n = lzf_decoded(LzfBytes(bytes.unsafe_ptr()), len(bytes), LzfBytes(text.unsafe_ptr()), len(text))
    _ = len(bytes)  # read through its words above
    text.resize(n, UInt8(0))
    return text^


def test_packed_texts() raises:
    """The three texts, and every damaged copy of their files an answer or a refusal."""
    var want: List[List[UInt8]] = [[1, 2, 0, 2, 1, 2, 0, 2, 1, 2, 0, 2, 1, 0, 0, 1], [1, 2, 1, 2, 1, 2, 1, 3, 5],
        [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 4]]
    for which in range(3):  # small-loop(the three forms)
        var got = _unpacked(which, _packed(which))
        require(len(got) == len(want[which]), "packed form " + String(which) + ": " + String(len(got)) + " bytes")
        for k in range(len(got)):  # small-loop(the text's bytes)
            require(got[k] == want[which][k], "packed form " + String(which) + ": byte " + String(k))
        var cases = damaged_cases(_packed(which), 1093, _CASES)
        for k in range(_CASES):  # small-loop(a few dozen bytes each)
            try:
                _ = _unpacked(which, cases[k].copy())
            except:
                pass


def test_packed_bounds() raises:
    """A length, a table's size, a stream's place, a code width: each number the file gives past what it may be is refused in
    its own words, before it sizes or places anything. Six zstd frames, which state one segment and their length in a byte
    (a block's three bytes are its size x 8 + 4 (compressed) + 1 (the last)), a `.Z` file and an lzf chunk of 14 bytes:
      0  the copy 'abc' in a frame of 2 bytes
      1  no literals, one sequence, its literals lengths' own table of 2^(5 + 5) states
      2  4 literals in 8 bytes, 2 + 4 + 4 x 16 + 8 x 2^14: a tree of 2 bytes and 4 streams, the first of 65535 bytes
      3  a sequence in the table of the block before the first
      4  a literal of a byte in the tree of the block before the first, 3 + 1 x 16 + 1 x 2^14
      5  a frame of the dictionary 5
      6  codes of at most 17 bits
      7  a byte, then a copy of 264 from 1 back."""
    var files: List[List[UInt8]] = [
        [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x02, 0x19, 0x00, 0x00, 0x61, 0x62, 0x63],
        [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x01, 0x25, 0x00, 0x00, 0x00, 0x01, 0x80, 0x05],
        [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x04, 0x5D, 0x00, 0x00, 0x46, 0x00, 0x02, 0x81, 0x21, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00],
        [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x01, 0x1D, 0x00, 0x00, 0x00, 0x01, 0xC0],
        [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x01, 0x25, 0x00, 0x00, 0x13, 0x40, 0x00, 0x01],
        [0x28, 0xB5, 0x2F, 0xFD, 0x21, 0x05, 0x01, 0x09, 0x00, 0x00, 0x61],
        [0x1F, 0x9D, 0x91],
        [0x00, 0x01, 0xE0, 0xFF, 0x00]]
    var words: List[String] = [
        String("a frame of more than the 2 bytes its header says"),
        String("an FSE table of more states than its code can have"),
        String("literals cut short"),
        String("sequences in the table of a block before them, which has none"),
        String("literals in the tree of a block before them, which has none"),
        String("written with a dictionary"),
        String("codes of at most 17 bits"),
        String("more text than a chunk")]
    for which in range(8):  # small-loop(a dozen bytes each)
        var said = String("")
        try:
            _ = _unpacked(max(which - 5, 0), files[which].copy())
        except error:
            said = String(error)
        require(said.find(words[which]) >= 0, "packed bound " + String(which) + ": '" + words[which] + "' expected, got '"
            + said + "'")


def test_xxh64() raises:
    """XXH64 with the seed 0 of nothing, of 'abc' and of 39 bytes (one stripe, no word, a half word and three bytes behind
    it): the published values, the third the xxhash package's own (4.1.0)."""
    var none = List[UInt8]()
    require(xxh64(none) == UInt64(0xEF46DB3751D8E999), "XXH64 of nothing")
    require(xxh64(mi_text_bytes("abc")) == UInt64(0x44BC2CF5AD770999), "XXH64 of abc")
    require(xxh64(mi_text_bytes("Nobody inspects the spammish repetition")) == UInt64(0xFBCEA83C8A378BF1), "XXH64 of 39 bytes")


def _of_hex(text: String) -> List[UInt8]:
    var digits = text.as_bytes()
    var out = List[UInt8](capacity=len(digits) // 2)
    for k in range(0, len(digits) - 1, 2):  # small-loop(a few kilobytes)
        var byte = 0
        for j in range(2):  # small-loop(two digits, lower case)
            var d = Int(digits[k + j])
            byte = 16 * byte + (d - 48 if d < 58 else d - 87)
        out.append(UInt8(byte))
    return out^


def test_real_packed_files() raises:
    """Files the reference writers made (checks/native_tests/packed_real_files.mojo), each text's length and the sum of its
    bytes as its writer said them: zstd's Huffman trees in FSE codes, sequences in tables of their own and of the block before
    them, four streams of literals, several frames and blocks, a skippable frame, checksums; compress's codes of 9 to 13 bits
    and its cleared table. A frame written with a dictionary is refused."""
    var files: List[String] = [real_zstd_text(), real_zstd_streams(), real_zstd_frames(), real_zstd_blocks(),
        real_compress_wide(), real_compress_clear()]
    var lengths: List[Int] = [1819, 1500, 900, 1600, 9000, 86000]
    var sums: List[Int] = [162169, 164759, 73072, 130611, 67637, 8563404]
    for which in range(6):  # small-loop(the files)
        var got = _unpacked(0 if which < 4 else 1, _of_hex(files[which]))
        var total = 0
        for k in range(len(got)):  # small-loop(at most 86000 bytes)
            total += Int(got[k])
        require(len(got) == lengths[which] and total == sums[which], "real packed file " + String(which) + ": "
            + String(lengths[which]) + " bytes of the sum " + String(sums[which]) + ", got " + String(len(got)) + " and "
            + String(total))
    var said = String("")
    try:
        _ = _unpacked(0, _of_hex(real_zstd_dictionary()))
    except error:
        said = String(error)
    require(said.find("written with a dictionary") >= 0, "a frame of a dictionary: '" + said + "'")


def test_real_cdf5() raises:
    """The 64-bit data file netCDF4 wrote: two record variables, so a record is 24 bytes of a and 3 of b padded to 4, and a
    fixed one."""
    var f = nc_from_bytes(String("check.nc"), _of_hex(real_cdf5()))
    require(f.record_size == 28, "a record is 28 bytes, got " + String(f.record_size))
    var names: List[String] = [String("a"), String("b"), String("c")]
    var sizes: List[Int] = [8, 1, 4]
    var base = 1099511627776.0  # 2^40
    var want: List[List[Float64]] = [[base, base + 1.0, base + 2.0, base + 3.0, base + 4.0, base + 5.0],
        [1.0, 2.0, 3.0, 250.0, 251.0, 252.0], [0.5, 1.5, -2.0]]
    for which in range(3):  # small-loop(the variables)
        var k = f.var_index(names[which])
        require(k >= 0, "the variable '" + names[which] + "'")
        var runs = nc_runs(f, f.vars[k])
        require(runs.runs * runs.values == len(want[which]), "the values of '" + names[which] + "'")
        require(len(nc_gathered(f, f.vars[k], runs)) == len(want[which]) * sizes[which], "the bytes of '" + names[which] + "'")
        for i in range(len(want[which])):  # small-loop(at most six values)
            var at = runs.begin + (i // runs.values) * runs.stride + (i % runs.values) * sizes[which]
            require(f.number(f.vars[k].nc_type, at) == want[which][i], "'" + names[which] + "' value " + String(i))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
