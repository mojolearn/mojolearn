# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane core-formats' medical image files (medimg/formats_nifti.mojo, medimg/formats_dicom.mojo,
medimg/formats_orient.mojo; the functions of core/schema/functions/medimage.json): light NIfTI and DICOM files are
written byte by byte here, read back through the core readers, and the writers' files read again.

Every expectation follows from the formats' definitions and nibabel's documented rules: a NIfTI voxel is raw *
scl_slope + scl_inter (float32 for int16 data); the sform is the affine when sform_code is set; the slices along the
third axis are [k, 0, a, b] = voxel (a, b, k); aff2axcodes of a positive diagonal is RAS, of diag(-1, 1, 1) LAS;
a DICOM series is ordered by ImagePositionPatient . cross(column cosines, row cosines) ascending (nibabel's
slice_indicator), its affine [col cosines * row spacing, row cosines * column spacing, normal * slice spacing |
position]; write_dicom's files carry the labels as unsigned 16-bit words with the derived-series elements.

Light fixtures (a 2 x 3 x 2 volume, a two-slice 2 x 3 series); the tests run in order, each a few calls.
The fault arm: medimg/sabotage/nifti_scl_inter.patch (the scaled read drops scl_inter: test_nifti_scaled_read
fails).

LANE FORMATS2 (2026-12-07): the same light volume (v(x, y, z) = x + 2 y + 6 z, shape (2, 3, 2)) written byte by
byte as an MGZ file, an Analyze pair with an SPM `.mat` (MATLAB v4) and a PAR/REC pair, read through nibabel.load's
dispatch (medimg/formats_load.mojo) and written back through write_nifti's targets (medimg/formats_write.mojo); the
expectations are the formats' definitions and nibabel's rules (module notes of formats_mgh / formats_analyze /
formats_parrec): an MGH affine Mdc^T delta with the translation Pxyz_c - MdcD dims / 2; an SPM2 Analyze slope from
cal / gl; a non-zero origin minus 1; a `.mat` "mat" times to_111; a transverse PAR/REC's PSL_TO_RAS . ACQ_TO_PSL .
zooms . centring; the planes sorted by slice number with each image's own rescale. nibabel's write scaling: integer
labels 1000 .. 1011 into uint8 are an intercept of 1000 (SlopeInter's _iu2iu); labels 0 / 150 / 300 into uint8 a
float32 slope of 300 / 255. RLE Lossless: two PackBits segments, most significant byte first; a Deflated series is
written deflated. The qform of diag(-2, 3, 4) has qfac -1 and the quaternion (0, 1, 0).
Fault arms: medimg/sabotage/mgh_centre.patch, analyze_origin.patch, parrec_rescale.patch, scale_intercept.patch,
dicom_rle_order.patch, orient_qfac.patch (each fails its test below).

LANE DICOM-JPEG (2026-12-07): hand-derived JPEG Baseline and 12-bit Extended frames (libjpeg's islow IDCT), a JPEG
Lossless frame (predictor 1) and a JPEG-LS frame (run, run interruption, regular samples), each decoded and compared
with the values its derivation gives (the note above `_jseg`); the encapsulated frame split with and without a Basic
Offset Table; a JPEG Baseline series read and written back Explicit VR Little Endian; a JPEG 2000 file refused by
name. Fault arms: medimg/sabotage/jpeg_extend.patch, jpeg_idct_row.patch, jpeg_lossless_initial.patch,
jpeg_ls_med.patch, jpeg_frames_bot.patch."""
from std.testing import TestSuite
from std.os import getenv, remove, listdir, rmdir
from std.ffi import external_call
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require as _require
from formats.formats_io import (
    MiVolume, MI_OUT_F32, MI_OUT_F64, MI_OUT_I64, mi_write_file, mi_make_dirs, mi_join, mi_put_u16, mi_put_u32,
    mi_put_f32, mi_append_u16, mi_append_u32, mi_text_bytes, mi_gzip, mi_deflate, mi_file_bytes, mi_f32, mi_f64,
)
from formats.formats_analyze import analyze_mat_bytes
from formats.formats_nifti import nifti_open, nifti_volume, nifti_fill, NII_INT16, NII_UINT8
from formats.formats_load import mi_open_volume
from formats.formats_write import mi_write_labels
from formats.formats_orient import mi_axcodes, mi_qform_words
from formats.jpeg_frames import jpeg_decode_frame, encap_frame_spans, encap_frame_bytes
from formats.formats_dicom import (
    dicom_open, dicom_series, dicom_volume, dicom_fill, dicom_write, dicom_text, dicom_us, dicom_has, T_ROWS,
    T_COLUMNS, T_BITS_ALLOCATED, T_PIXEL_DATA, T_IMAGE_TYPE, T_SERIES_DESCRIPTION, T_SOURCE_IMAGE_SEQUENCE,
    T_SOP_INSTANCE,
)


def _base(name: String) -> String:
    return (getenv("TMPDIR", "/tmp") + "/mojolearn-check-medimage-" + String(Int(external_call["getpid", Int32]()))
            + "-" + name)


def _drop(path: String):
    try:
        remove(path)
    except:
        pass


def _nifti_bytes(slope: Float64, inter: Float64) -> List[UInt8]:
    """A NIfTI-1 single file, little-endian: int16 voxels v(x, y, z) = x + 2 y + 6 z of a (2, 3, 2) volume, zooms
    (2, 3, 4), the sform [[2, 0, 0, 10], [0, 3, 0, 20], [0, 0, 4, 30]] (sform_code 1)."""
    var h = List[UInt8](length=352, fill=UInt8(0))
    mi_put_u32(h, 0, 348, False)
    mi_put_u16(h, 40, 3, False)
    mi_put_u16(h, 42, 2, False)
    mi_put_u16(h, 44, 3, False)
    mi_put_u16(h, 46, 2, False)
    for k in range(4):  # dim[4..7]
        mi_put_u16(h, 48 + 2 * k, 1, False)
    mi_put_u16(h, 70, NII_INT16, False)
    mi_put_u16(h, 72, 16, False)
    mi_put_f32(h, 76, 1.0, False)
    mi_put_f32(h, 80, 2.0, False)
    mi_put_f32(h, 84, 3.0, False)
    mi_put_f32(h, 88, 4.0, False)
    mi_put_f32(h, 108, 352.0, False)
    mi_put_f32(h, 112, slope, False)
    mi_put_f32(h, 116, inter, False)
    mi_put_u16(h, 254, 1, False)
    var srow: List[Float64] = [2.0, 0.0, 0.0, 10.0, 0.0, 3.0, 0.0, 20.0, 0.0, 0.0, 4.0, 30.0]
    for k in range(12):
        mi_put_f32(h, 280 + 4 * k, srow[k], False)
    h[344] = UInt8(110)
    h[345] = UInt8(43)
    h[346] = UInt8(49)
    for z in range(2):
        for y in range(3):
            for x in range(2):
                mi_append_u16(h, x + 2 * y + 6 * z)
    return h^


def test_nifti_scaled_read() raises:
    var path = _base("scaled.nii")
    mi_write_file(path, _nifti_bytes(2.0, 1.0))
    var f = nifti_open(path)
    var v = nifti_volume(f, 2, True)
    _require(len(v.shape) == 4 and v.shape[0] == 2 and v.shape[1] == 1 and v.shape[2] == 2 and v.shape[3] == 3,
             "read_image of a (2, 3, 2) volume along axis 2 is (2, 1, 2, 3)")
    var out = List[Float32](length=v.count(), fill=Float32(0))
    nifti_fill(f, v, Int(out.unsafe_ptr()))
    for k in range(2):
        for a in range(2):
            for b in range(3):
                var want = Float32(2 * (a + 2 * b + 6 * k) + 1)
                _require(out[(k * 2 + a) * 3 + b] == want, "voxel (a, b, k) is raw * scl_slope + scl_inter")
    _require(v.affine[0] == 2.0 and v.affine[3] == 10.0 and v.affine[5] == 3.0 and v.affine[11] == 30.0
             and v.affine[15] == 1.0, "the sform is the affine when sform_code is set")
    _require(len(v.spacing) == 3 and v.spacing[2] == 4.0, "the zooms are pixdim[1..3]")
    _require(v.orientation[0] == "R" and v.orientation[1] == "A" and v.orientation[2] == "S",
             "a positive diagonal is RAS")
    _require(v.slice_axis == 2 and len(v.order) == 3 and v.order[0] == 2, "the slices are taken along axis 2")
    _drop(path)


def test_nifti_mask_write_gzip() raises:
    var path = _base("mask.nii")
    mi_write_file(path, _nifti_bytes(0.0, 0.0))
    var f = nifti_open(path)
    var v = nifti_volume(f, 2, False)
    _require(v.out_dtype == MI_OUT_I64 and v.dtype_name == "int16", "an unscaled int16 mask reads as int16 labels")
    var labels = List[Int64](length=v.count(), fill=Int64(0))
    nifti_fill(f, v, Int(labels.unsafe_ptr()))
    var as_i32 = List[Int32](length=len(labels), fill=Int32(0))
    for k in range(len(labels)):
        as_i32[k] = Int32(labels[k])
    var out_path = _base("labels.nii.gz")
    mi_write_labels(Int(as_i32.unsafe_ptr()), 2, v.shape, v.header, v.affine, v.spacing, v.order, v.voxel_shape,
                    out_path, String("uint8"))
    # lane native-fix (2026-12-08): the labels named after the writer reads them by address (freed at their last
    # named use: the written file held freed words at de88929710)
    _ = len(as_i32)
    var g = nifti_open(out_path)
    var w = nifti_volume(g, 2, False)
    _require(w.dtype_name == "uint8" and w.shape[0] == 2 and w.shape[1] == 2 and w.shape[2] == 3,
             "write_nifti stores uint8 labels of the image's voxel shape")
    var back = List[Int64](length=w.count(), fill=Int64(0))
    nifti_fill(g, w, Int(back.unsafe_ptr()))
    for k in range(len(back)):
        _require(back[k] == labels[k], "the written labels read back unchanged")
    _require(w.affine[3] == 10.0, "the written file keeps the image's affine")
    _drop(path)
    _drop(out_path)


def test_axcodes() raises:
    var a = List[Float64](length=16, fill=0.0)
    a[0] = -1.0
    a[5] = 1.0
    a[10] = 1.0
    a[15] = 1.0
    var ras = mi_axcodes(a, False)
    _require(ras[0] == "L" and ras[1] == "A" and ras[2] == "S", "diag(-1, 1, 1) is LAS")
    a[0] = 1.0
    var lps = mi_axcodes(a, True)
    _require(lps[0] == "L" and lps[1] == "P" and lps[2] == "S", "a positive diagonal under the LPS labels is LPS")
    var swapped = List[Float64](length=16, fill=0.0)
    swapped[1] = 2.0
    swapped[4] = 3.0
    swapped[10] = -1.0
    swapped[15] = 1.0
    var codes = mi_axcodes(swapped, False)
    _require(codes[0] == "A" and codes[1] == "R" and codes[2] == "I", "swapped axes name their world directions")


def _el(mut out: List[UInt8], group: Int, element: Int, vr: String, var value: List[UInt8]):
    """One explicit VR little-endian element (value padded to even length with a space, a binary one with zero)."""
    if len(value) % 2 == 1:
        value.append(UInt8(0) if vr == "UI" or vr == "OB" or vr == "OW" or vr == "US" else UInt8(32))
    mi_append_u16(out, group)
    mi_append_u16(out, element)
    var vb = vr.as_bytes()
    out.append(vb[0])
    out.append(vb[1])
    if vr == "OB" or vr == "OW" or vr == "SQ" or vr == "UN" or vr == "UT":
        mi_append_u16(out, 0)
        mi_append_u32(out, len(value))
    else:
        mi_append_u16(out, len(value))
    out.extend(value^)


def _us(v: Int) -> List[UInt8]:
    var out = List[UInt8]()
    mi_append_u16(out, v)
    return out^


def _slice_bytes(z: Int, instance: String) raises -> List[UInt8]:
    """A DICOM Part 10 slice (Explicit VR Little Endian): 2 rows x 3 columns of uint16 10 z + i at position (0, 0, z),
    orientation (1, 0, 0, 0, 1, 0), spacing (0.5, 0.5), thickness 2, rescale slope 1 / intercept 0."""
    return _slice_bytes_ts(z, instance, 0)


def _rle_pixels(z: Int) -> List[UInt8]:
    """The encapsulated Pixel Data of one RLE Lossless frame of 2 x 3 uint16 300 + 10 z + i: the offset table item,
    one fragment (the 64-byte RLE header: 2 segments at 64 and 71; each a literal run of six bytes, the most
    significant bytes first), the sequence delimiter."""
    var frame = List[UInt8](length=64, fill=UInt8(0))
    mi_put_u32(frame, 0, 2, False)
    mi_put_u32(frame, 4, 64, False)
    mi_put_u32(frame, 8, 71, False)
    frame.append(UInt8(5))
    for i in range(6):
        frame.append(UInt8((300 + 10 * z + i) >> 8))
    frame.append(UInt8(5))
    for i in range(6):
        frame.append(UInt8((300 + 10 * z + i) & 255))
    frame.append(UInt8(0))  # even length
    var out = List[UInt8]()
    mi_append_u16(out, 0x7FE0)
    mi_append_u16(out, 0x0010)
    out.append(UInt8(79))  # "OB"
    out.append(UInt8(66))
    mi_append_u16(out, 0)
    mi_append_u32(out, 0xFFFFFFFF)
    mi_append_u16(out, 0xFFFE)
    mi_append_u16(out, 0xE000)
    mi_append_u32(out, 0)
    mi_append_u16(out, 0xFFFE)
    mi_append_u16(out, 0xE000)
    mi_append_u32(out, len(frame))
    out.extend(frame^)
    mi_append_u16(out, 0xFFFE)
    mi_append_u16(out, 0xE0DD)
    mi_append_u32(out, 0)
    return out^


def _slice_bytes_ts(z: Int, instance: String, mode: Int) raises -> List[UInt8]:
    """_slice_bytes in transfer syntax `mode`: 0 Explicit VR Little Endian, 1 RLE Lossless (pixels 300 + 10 z + i),
    2 Deflated Explicit VR Little Endian (the dataset raw-deflated after the meta)."""
    var ts = String("1.2.840.10008.1.2.1")
    if mode == 1:
        ts = String("1.2.840.10008.1.2.5")
    elif mode == 2:
        ts = String("1.2.840.10008.1.2.1.99")
    var meta = List[UInt8]()
    var version = List[UInt8]()
    version.append(UInt8(0))
    version.append(UInt8(1))
    _el(meta, 0x0002, 0x0001, "OB", version^)
    _el(meta, 0x0002, 0x0002, "UI", mi_text_bytes("1.2.840.10008.5.1.4.1.1.2"))
    _el(meta, 0x0002, 0x0003, "UI", mi_text_bytes(instance))
    _el(meta, 0x0002, 0x0010, "UI", mi_text_bytes(ts))
    var head = List[UInt8](length=128, fill=UInt8(0))
    head.extend(mi_text_bytes("DICM"))
    var length = List[UInt8]()
    mi_append_u32(length, len(meta))
    _el(head, 0x0002, 0x0000, "UL", length^)
    head.extend(meta^)
    var out = List[UInt8]()
    _el(out, 0x0008, 0x0008, "CS", mi_text_bytes("ORIGINAL\\PRIMARY"))
    _el(out, 0x0008, 0x0016, "UI", mi_text_bytes("1.2.840.10008.5.1.4.1.1.2"))
    _el(out, 0x0008, 0x0018, "UI", mi_text_bytes(instance))
    _el(out, 0x0018, 0x0050, "DS", mi_text_bytes("2"))
    _el(out, 0x0020, 0x000E, "UI", mi_text_bytes("1.2.3.4"))
    _el(out, 0x0020, 0x0011, "IS", mi_text_bytes("1"))
    _el(out, 0x0020, 0x0032, "DS", mi_text_bytes("0\\0\\" + String(z)))
    _el(out, 0x0020, 0x0037, "DS", mi_text_bytes("1\\0\\0\\0\\1\\0"))
    _el(out, 0x0028, 0x0002, "US", _us(1))
    _el(out, 0x0028, 0x0004, "CS", mi_text_bytes("MONOCHROME2"))
    _el(out, 0x0028, 0x0010, "US", _us(2))
    _el(out, 0x0028, 0x0011, "US", _us(3))
    _el(out, 0x0028, 0x0030, "DS", mi_text_bytes("0.5\\0.5"))
    _el(out, 0x0028, 0x0100, "US", _us(16))
    _el(out, 0x0028, 0x0101, "US", _us(16))
    _el(out, 0x0028, 0x0102, "US", _us(15))
    _el(out, 0x0028, 0x0103, "US", _us(0))
    _el(out, 0x0028, 0x1050, "DS", mi_text_bytes("40"))
    _el(out, 0x0028, 0x1052, "DS", mi_text_bytes("0"))
    _el(out, 0x0028, 0x1053, "DS", mi_text_bytes("1"))
    if mode == 1:
        out.extend(_rle_pixels(z))
    else:
        var pixels = List[UInt8]()
        for i in range(6):
            mi_append_u16(pixels, 10 * z + i)
        _el(out, 0x7FE0, 0x0010, "OW", pixels^)
    if mode == 2:
        var packed = mi_deflate(out, -15, -1)
        if len(packed) % 2 == 1:
            packed.append(UInt8(0))
        head.extend(packed^)
    else:
        head.extend(out^)
    return head^


def test_dicom_series_read_write() raises:
    var root = _base("series")
    mi_make_dirs(root)
    var a = mi_join(root, "a.dcm")
    var b = mi_join(root, "b.dcm")
    mi_write_file(a, _slice_bytes(2, "1.2.3.4.10"))
    mi_write_file(b, _slice_bytes(0, "1.2.3.4.11"))
    var paths: List[String] = [a.copy(), b.copy()]
    var series = dicom_series(paths)
    var v = dicom_volume(series, True)
    _require(v.shape[0] == 2 and v.shape[1] == 1 and v.shape[2] == 2 and v.shape[3] == 3,
             "a two-slice 2 x 3 series reads as (2, 1, 2, 3)")
    # the normal cross((0, 1, 0), (1, 0, 0)) = (0, 0, -1): the indicator is -z, so z = 2 comes first
    _require(v.files[0] == a and v.affine[11] == 2.0, "the slices are ordered by nibabel's slice_indicator")
    _require(v.affine[1] == 0.5 and v.affine[4] == 0.5 and v.affine[10] == -2.0,
             "the affine is the rotation times the voxel sizes")
    var out = List[Float32](length=v.count(), fill=Float32(0))
    dicom_fill(series, v, Int(out.unsafe_ptr()))
    for i in range(6):
        _require(out[i] == Float32(20 + i) and out[6 + i] == Float32(i), "each slice's pixels in slice order")
    var labels = List[Int32](length=12, fill=Int32(0))
    for i in range(12):
        labels[i] = Int32(i % 3)
    var shape: List[Int] = [2, 2, 3]
    var target = mi_join(root, "out")
    var written = dicom_write(Int(labels.unsafe_ptr()), 2, shape, v.files, v.voxel_shape, target,
                              String("Mojolearn segmentation"))
    _ = len(labels)  # lane native-fix: named after the writer reads it by address (freed at its last named use)
    _require(len(written) == 2, "one file per slice")
    var w = dicom_open(written[0])
    _require(dicom_us(w, T_ROWS, 0) == 2 and dicom_us(w, T_COLUMNS, 0) == 3 and dicom_us(w, T_BITS_ALLOCATED, 0) == 16,
             "the pixel module of a 2 x 3 uint16 plane")
    _require(dicom_text(w, T_IMAGE_TYPE) == "DERIVED\\SECONDARY", "a derived image")
    _require(dicom_text(w, T_SERIES_DESCRIPTION) == "Mojolearn segmentation", "the new series' description")
    _require(dicom_has(w, T_SOURCE_IMAGE_SEQUENCE), "the source image is referenced")
    _require(dicom_text(w, T_SOP_INSTANCE).startswith("2.25."), "a 2.25 UID")
    _require(not dicom_has(w, 0x00281050), "the source's window is left out")
    var again = dicom_series(written)
    var labels_read = dicom_volume(again, False)
    var back = List[Int64](length=labels_read.count(), fill=Int64(0))
    dicom_fill(again, labels_read, Int(back.unsafe_ptr()))
    for i in range(12):
        _require(back[i] == Int64(i % 3), "the written labels read back")
    for k in range(len(written)):
        _drop(written[k])
    _drop(a)
    _drop(b)
    try:
        rmdir(target)
        rmdir(root)
    except:
        pass


# ---- lane formats2


def _volume_check(got: List[Float32], scale: Float32, shift: Float32, what: String) raises:
    """The (2, 1, 2, 3) slices along axis 2 of v(x, y, z) = x + 2 y + 6 z, each scale * v + shift."""
    for k in range(2):
        for a in range(2):
            for b in range(3):
                var want = scale * Float32(a + 2 * b + 6 * k) + shift
                _require(got[(k * 2 + a) * 3 + b] == want, what)


def _mgh_bytes() -> List[UInt8]:
    """An MGH file: int16 (type 4) v(x, y, z) of shape (2, 3, 2), delta (2, 3, 4), Mdc the identity, Pxyz_c
    (10, 20, 30), big-endian, the mrparams footer (2000, 90, 30, 0)."""
    var h = List[UInt8](length=284 + 24 + 16, fill=UInt8(0))
    mi_put_u32(h, 0, 1, True)
    mi_put_u32(h, 4, 2, True)
    mi_put_u32(h, 8, 3, True)
    mi_put_u32(h, 12, 2, True)
    mi_put_u32(h, 16, 1, True)
    mi_put_u32(h, 20, 4, True)
    mi_put_u16(h, 28, 1, True)
    mi_put_f32(h, 30, 2.0, True)
    mi_put_f32(h, 34, 3.0, True)
    mi_put_f32(h, 38, 4.0, True)
    mi_put_f32(h, 42, 1.0, True)
    mi_put_f32(h, 58, 1.0, True)
    mi_put_f32(h, 74, 1.0, True)
    mi_put_f32(h, 78, 10.0, True)
    mi_put_f32(h, 82, 20.0, True)
    mi_put_f32(h, 86, 30.0, True)
    for t in range(12):
        mi_put_u16(h, 284 + 2 * t, t, True)  # Fortran index t = x + 2 y + 6 z is the value itself
    mi_put_f32(h, 308, 2000.0, True)
    mi_put_f32(h, 312, 90.0, True)
    mi_put_f32(h, 316, 30.0, True)
    return h^


def test_mgh_read_write() raises:
    var path = _base("vol.mgz")
    mi_write_file(path, mi_gzip(_mgh_bytes()))
    var f = mi_open_volume(path)
    var v = nifti_volume(f, 2, True)
    var out = List[Float32](length=v.count(), fill=Float32(0))
    nifti_fill(f, v, Int(out.unsafe_ptr()))
    _volume_check(out, 1.0, 0.0, "an MGZ file's voxels, big-endian int16, sliced along axis 2")
    # MdcD = diag(2, 3, 4); translation Pxyz_c - MdcD . (2, 3, 2) / 2 = (10 - 2, 20 - 4.5, 30 - 4)
    _require(v.affine[0] == 2.0 and v.affine[5] == 3.0 and v.affine[10] == 4.0, "the MGH affine's MdcD")
    _require(v.affine[3] == 8.0 and v.affine[7] == 15.5 and v.affine[11] == 26.0,
             "the MGH affine's translation is Pxyz_c minus the volume's centre")
    _require(v.orientation[0] == "R" and v.orientation[1] == "A" and v.orientation[2] == "S", "an MGH image is RAS")
    _require(v.spacing[0] == 2.0 and v.spacing[2] == 4.0, "the MGH zooms are delta")
    var m = nifti_volume(f, 2, False)
    _require(m.out_dtype == MI_OUT_I64 and m.dtype_name == "int16", "an MGH int16 mask reads as int16 labels")
    var labels = List[Int32](length=12, fill=Int32(0))
    for k in range(2):
        for a in range(2):
            for b in range(3):
                labels[(k * 2 + a) * 3 + b] = Int32(a + 2 * b + 6 * k)
    var shape: List[Int] = [2, 2, 3]
    var mgz = _base("labels.mgz")
    mi_write_labels(Int(labels.unsafe_ptr()), 2, shape, m.header, m.affine, m.spacing, m.order, m.voxel_shape, mgz,
                    String("uint8"))
    var g = mi_open_volume(mgz)
    var w = nifti_volume(g, 2, False)
    _require(w.dtype_name == "uint8" and w.affine[3] == 8.0 and w.affine[11] == 26.0,
             "write_nifti to an .mgz keeps the MGH header's affine and stores uint8")
    var back = List[Int64](length=w.count(), fill=Int64(0))
    nifti_fill(g, w, Int(back.unsafe_ptr()))
    for i in range(12):
        _require(back[i] == Int64(labels[i]), "the MGZ labels read back")
    _require(len(w.header) == 300 and mi_f32(w.header, 284, True) == 2000.0, "the source's mrparams footer is kept")
    # a NIfTI target from the MGH image: Nifti1Image.from_image, the affine as the sform
    var nii = _base("from_mgh.nii")
    mi_write_labels(Int(labels.unsafe_ptr()), 2, shape, m.header, m.affine, m.spacing, m.order, m.voxel_shape, nii,
                    String("int16"))
    _ = labels^
    var n = nifti_open(nii)
    var nv = nifti_volume(n, 2, False)
    _require(nv.affine[3] == 8.0 and nv.affine[7] == 15.5 and nv.affine[0] == 2.0,
             "a NIfTI written from an MGH image carries its affine (sform 'aligned')")
    _drop(path)
    _drop(mgz)
    _drop(nii)


def _analyze_header() -> List[UInt8]:
    """An Analyze 7.5 header (little-endian, no NIfTI magic): uint8 (2, 3, 2), pixdim (2, 3, 4), vox_offset 0,
    funused1 0, cal_max 20 / cal_min 0, glmax 10 / glmin 0 (SPM2's slope 2), origin (1, 1, 1)."""
    var h = List[UInt8](length=348, fill=UInt8(0))
    mi_put_u32(h, 0, 348, False)
    mi_put_u16(h, 40, 3, False)
    mi_put_u16(h, 42, 2, False)
    mi_put_u16(h, 44, 3, False)
    mi_put_u16(h, 46, 2, False)
    for k in range(4):
        mi_put_u16(h, 48 + 2 * k, 1, False)
    mi_put_u16(h, 70, 2, False)
    mi_put_u16(h, 72, 8, False)
    mi_put_f32(h, 80, 2.0, False)
    mi_put_f32(h, 84, 3.0, False)
    mi_put_f32(h, 88, 4.0, False)
    mi_put_f32(h, 124, 20.0, False)
    mi_put_u32(h, 140, 10, False)
    for k in range(3):
        mi_put_u16(h, 253 + 2 * k, 1, False)
    return h^


def test_analyze_read_mat_write() raises:
    var hdr = _base("ana.hdr")
    var img = _base("ana.img")
    var mat = _base("ana.mat")
    mi_write_file(hdr, _analyze_header())
    var voxels = List[UInt8]()
    for t in range(12):
        voxels.append(UInt8(t))
    mi_write_file(img, voxels)
    var f = mi_open_volume(hdr)
    var v = nifti_volume(f, 2, True)
    var out = List[Float32](length=v.count(), fill=Float32(0))
    nifti_fill(f, v, Int(out.unsafe_ptr()))
    _volume_check(out, 2.0, 0.0, "SPM2's cal / gl slope (20 - 0) / (10 - 0) scales the Analyze voxels")
    _require(v.affine[0] == -2.0 and v.affine[3] == 0.0 and v.affine[5] == 3.0 and v.affine[11] == 0.0,
             "the origin (1, 1, 1) minus 1 is voxel 0; x flipped")
    _require(v.orientation[0] == "L" and v.orientation[1] == "A" and v.orientation[2] == "S", "an Analyze image is LAS")
    var m = nifti_volume(f, 2, False)
    _require(m.out_dtype == MI_OUT_F64 and m.dtype_name == "float64", "a float64 slope reads the mask in float64")
    # SPM's .mat: mat = A . from_111 is read back as A
    var a = List[Float64](length=16, fill=0.0)
    a[0] = 1.0
    a[5] = 1.0
    a[10] = 1.0
    a[15] = 1.0
    a[3] = 5.0
    a[7] = 6.0
    a[11] = 7.0
    mi_write_file(mat, analyze_mat_bytes(a))
    var raw = mi_file_bytes(mat, "missing")
    _require(mi_f64(raw, 150 + 24 + 12 * 8, False) == 4.0, "the .mat's mat[0, 3] is A[0, 3] - (A[0, 0] + A[0, 1] + A[0, 2])")
    var g = mi_open_volume(hdr)
    var gv = nifti_volume(g, 2, False)
    _require(gv.affine[3] == 5.0 and gv.affine[7] == 6.0 and gv.affine[11] == 7.0 and gv.affine[0] == 1.0,
             "the .mat beside the pair overrides the origin affine")
    # write_nifti to an Analyze pair: header, image and .mat
    var labels = List[Int64](length=12, fill=Int64(0))
    for k in range(2):
        for a2 in range(2):
            for b in range(3):
                labels[(k * 2 + a2) * 3 + b] = Int64(a2 + 2 * b + 6 * k)
    var shape: List[Int] = [2, 2, 3]
    var out_hdr = _base("lab.hdr")
    mi_write_labels(Int(labels.unsafe_ptr()), 3, shape, gv.header, gv.affine, gv.spacing, gv.order, gv.voxel_shape,
                    out_hdr, String("uint8"))
    var w = mi_open_volume(out_hdr)
    var wv = nifti_volume(w, 2, False)
    _require(wv.out_dtype == MI_OUT_I64 and wv.dtype_name == "uint8", "the written pair's scl_slope 1: unscaled labels")
    var back = List[Int64](length=wv.count(), fill=Int64(0))
    nifti_fill(w, wv, Int(back.unsafe_ptr()))
    for i in range(12):
        _require(back[i] == labels[i], "the Analyze labels read back")
    _require(wv.affine[3] == 5.0 and wv.affine[11] == 7.0, "the written .mat carries the affine")
    _drop(hdr)
    _drop(img)
    _drop(mat)
    _drop(out_hdr)
    _drop(_base("lab.img"))
    _drop(_base("lab.mat"))


def _par_row(number: Int, intercept: Int, slope: Int) -> String:
    """One V4.2 image row: recon 2 x 3, 16 bits, thickness 4, gap 0, transverse, spacing (2, 3)."""
    return (String(number) + " 1 1 1 0 2 0 16 100 2 3 " + String(intercept) + " " + String(slope)
            + " 1 0 0 0 0 0 0 0 0 4 0 0 1 0 0 2 3 0 0 0 0 1 90 0 0 0 0 0\n")


def test_parrec_read() raises:
    var par = _base("scan.PAR")
    var rec = _base("scan.REC")
    var text = String("# === DATA DESCRIPTION FILE ===\n")
    text += "# CLINICAL TRYOUT             Research image export tool     V4.2\n"
    text += ".    Max. number of slices/locations    :   2\n"
    text += ".    Max. number of dynamics            :   1\n"
    text += ".    Angulation midslice(ap,fh,rl)[degr]:   0.000  0.000  0.000\n"
    text += ".    Off Centre midslice(ap,fh,rl) [mm] :   0.000  0.000  0.000\n"
    text += ".    Repetition time [ms]               :   2000.0\n"
    text += "# === IMAGE INFORMATION ===\n"
    text += _par_row(2, 0, 1)
    text += _par_row(1, 1, 2)
    text += "# === END OF DATA DESCRIPTION FILE ===\n"
    mi_write_file(par, mi_text_bytes(text))
    var pixels = List[UInt8]()
    for i in range(6):
        mi_append_u16(pixels, i)  # image 0: slice 2
    for i in range(6):
        mi_append_u16(pixels, 10 + i)  # image 1: slice 1
    mi_write_file(rec, pixels)
    var f = mi_open_volume(par)
    var v = nifti_volume(f, 2, True)
    var out = List[Float32](length=v.count(), fill=Float32(0))
    nifti_fill(f, v, Int(out.unsafe_ptr()))
    for a in range(2):
        for b in range(3):
            _require(out[a * 3 + b] == Float32((10 + a + 2 * b) * 2 + 1),
                     "slice 1 (the second row) first, with its own rescale slope 2 and intercept 1")
            _require(out[6 + a * 3 + b] == Float32(a + 2 * b), "slice 2 (the first row) second, unscaled")
    # PSL_TO_RAS . ACQ_TO_PSL[transverse] . diag(2, 3, 4) . centring
    _require(v.affine[0] == -2.0 and v.affine[3] == 1.0 and v.affine[5] == -3.0 and v.affine[7] == 3.0
             and v.affine[10] == 4.0 and v.affine[11] == -2.0, "a transverse PAR/REC's affine")
    _require(v.orientation[0] == "L" and v.orientation[1] == "P" and v.orientation[2] == "S", "a transverse scan is LPS")
    var m = nifti_volume(f, 2, False)
    _require(m.out_dtype == MI_OUT_F64, "PAR/REC masks are float64 (the 'dv' scaling always applies)")
    _drop(par)
    _drop(rec)


def test_write_scaling() raises:
    var path = _base("scale.nii")
    mi_write_file(path, _nifti_bytes(0.0, 0.0))
    var f = nifti_open(path)
    var v = nifti_volume(f, 2, False)
    var shape: List[Int] = [2, 2, 3]
    # integer labels 1000 .. 1011 into uint8: SlopeInter's intercept alone (1000), slope 1
    var shifted = List[Int32](length=12, fill=Int32(0))
    for i in range(12):
        shifted[i] = Int32(1000 + i)
    var shift_path = _base("shift.nii")
    mi_write_labels(Int(shifted.unsafe_ptr()), 2, shape, v.header, v.affine, v.spacing, v.order, v.voxel_shape,
                    shift_path, String("uint8"))
    _ = len(shifted)  # lane native-fix: named after the writer reads it by address (freed at its last named use)
    var g = nifti_open(shift_path)
    _require(mi_f32(g.head, 112, False) == 1.0 and mi_f32(g.head, 116, False) == 1000.0,
             "nibabel stores labels 1000 .. 1011 in uint8 as an intercept of 1000")
    var gv = nifti_volume(g, 2, False)
    var back = List[Float32](length=gv.count(), fill=Float32(0))
    nifti_fill(g, gv, Int(back.unsafe_ptr()))
    for i in range(12):
        _require(back[i] == Float32(1000 + i), "the shifted labels read back exactly")
    # labels 0 / 150 / 300 into uint8: a float32 slope 300 / 255, no intercept
    var wide = List[Int32](length=12, fill=Int32(0))
    for i in range(12):
        wide[i] = Int32((i % 3) * 150)
    var slope_path = _base("slope.nii")
    mi_write_labels(Int(wide.unsafe_ptr()), 2, shape, v.header, v.affine, v.spacing, v.order, v.voxel_shape,
                    slope_path, String("uint8"))
    var s = nifti_open(slope_path)
    _require(mi_f32(s.head, 112, False) == Float64(Float32(300.0 / 255.0)) and mi_f32(s.head, 116, False) == 0.0,
             "nibabel scales 0 .. 300 into uint8 by a slope of 300 / 255")
    var sv = nifti_volume(s, 2, False)
    var sback = List[Float32](length=sv.count(), fill=Float32(0))
    nifti_fill(s, sv, Int(sback.unsafe_ptr()))
    for i in range(12):
        _require(abs(Float64(sback[i]) - Float64(wide[i])) < 0.6, "the scaled labels read back within half a step")
    _drop(path)
    _drop(shift_path)
    _drop(slope_path)


def test_dicom_rle_deflated() raises:
    var root = _base("rle")
    mi_make_dirs(root)
    var a = mi_join(root, "a.dcm")
    var b = mi_join(root, "b.dcm")
    mi_write_file(a, _slice_bytes_ts(2, "1.2.3.5.10", 1))
    mi_write_file(b, _slice_bytes_ts(0, "1.2.3.5.11", 1))
    var paths: List[String] = [a.copy(), b.copy()]
    var series = dicom_series(paths)
    var v = dicom_volume(series, False)
    var out = List[Int64](length=v.count(), fill=Int64(0))
    dicom_fill(series, v, Int(out.unsafe_ptr()))
    for i in range(6):
        _require(out[i] == Int64(320 + i) and out[6 + i] == Int64(300 + i),
                 "RLE Lossless: two segments, most significant byte first, in slice order")
    var c = mi_join(root, "c.dcm")
    var d = mi_join(root, "d.dcm")
    mi_write_file(c, _slice_bytes_ts(2, "1.2.3.6.10", 2))
    mi_write_file(d, _slice_bytes_ts(0, "1.2.3.6.11", 2))
    var dpaths: List[String] = [c.copy(), d.copy()]
    var dseries = dicom_series(dpaths)
    var dv = dicom_volume(dseries, False)
    var dout = List[Int64](length=dv.count(), fill=Int64(0))
    dicom_fill(dseries, dv, Int(dout.unsafe_ptr()))
    for i in range(6):
        _require(dout[i] == Int64(20 + i) and dout[6 + i] == Int64(i), "a Deflated series reads")
    var labels = List[Int32](length=12, fill=Int32(0))
    for i in range(12):
        labels[i] = Int32(i % 4)
    var shape: List[Int] = [2, 2, 3]
    var target = mi_join(root, "out")
    var written = dicom_write(Int(labels.unsafe_ptr()), 2, shape, dv.files, dv.voxel_shape, target,
                              String("Mojolearn segmentation"))
    _ = len(labels)  # lane native-fix: named after the writer reads it by address (freed at its last named use)
    var w = dicom_open(written[0])
    _require(w.ts == "1.2.840.10008.1.2.1.99", "a Deflated source is written deflated")
    var again = dicom_series(written)
    var av = dicom_volume(again, False)
    var aout = List[Int64](length=av.count(), fill=Int64(0))
    dicom_fill(again, av, Int(aout.unsafe_ptr()))
    for i in range(12):
        _require(aout[i] == Int64(i % 4), "the deflated labels read back")
    for k in range(len(written)):
        _drop(written[k])
    _drop(a)
    _drop(b)
    _drop(c)
    _drop(d)
    try:
        rmdir(target)
        rmdir(root)
    except:
        pass


# ---- lane dicom-jpeg
#
# Every fixture below is derived by hand (nothing downloaded or generated):
# JPEG BASELINE (8 x 8, one component, quantization all 1, DC table: one code "0" -> size 8 (12-bit: size 13); AC
#   table: "0" -> run 0 / size 7, "10" -> EOB): DC -224 (8-bit) or 8000 (12-bit), the coefficient (0, 1) 64, EOB.
#   The scan's bits are DC "0" + the difference's bits, AC "0" + 1000000, EOB "10", padded with ones:
#   8-bit 0 00011111 0 1000000 10 11111 = 0F A0 5F; 12-bit 0 1111101000000 0 1000000 10 = 7D 01 02.
#   jpeg_idct_islow of DC D and AC C at (0, 1) gives every row the same eight samples: centre + ((8192 D + C k + 32768)
#   >> 16) for k = 11363, 9633, 6437, 2260, -2260, -6437, -9633, -11363 (the odd part's tmp3, tmp2, tmp1, tmp0 of
#   a lone ws[1] = C << PASS1_BITS; the even part 8192 D << PASS1_BITS; the row descale 2^-(16 + PASS1_BITS)):
#   8-bit (centre 128) 111 109 106 102 98 94 91 89; 12-bit (centre 2048, D 8000) 3059 3057 3054 3050 3046 3042 3039
#   3037.
# JPEG LOSSLESS (P 16, 2 x 3, predictor 1, Pt 0; DC table "0" -> 1, "10" -> 2, "110" -> 15): samples 300 .. 305;
#   differences 300 - 32768 = -32468 (size 15, bits 000000100101011), 1, 1, 3 (Rb of the row start), 1, 1:
#   110 000000100101011 0 1 0 1 10 11 0 1 0 1 + 11 = C0 4A D6 D7.
# JPEG-LS (P 8, 2 x 2 [[0, 5], [3, 4]], NEAR 0, defaults T1 3 T2 7 T3 21 RESET 64, A 4 N 1): line 1 a run of one
#   ("1", RUNindex 1), the interruption "0" with J[1] = 0 bits, the sample 5 (RItype 1, TEMP 4, k 2, EMErrval 9:
#   00 1 01); line 2 sample 3 regular (gradients (5, 0, 0): context (2, 0, 0), MED 0, k 2, MErrval 6: 0 1 10) and
#   sample 4 regular (gradients (0, 5, -3): context (0, 2, -2), MED max(3, 5) = 5, k 2, error -1, MErrval 1: 1 01):
#   1000101 0110 101 + 00 = 8A D4.


def _jseg(mut out: List[UInt8], marker: Int, var body: List[UInt8]):
    """One JPEG marker segment: 0xFF, the marker, the big-endian length, the body."""
    out.append(UInt8(0xFF))
    out.append(UInt8(marker))
    var n = len(body) + 2
    out.append(UInt8(n >> 8))
    out.append(UInt8(n & 255))
    out.extend(body^)


def _jhuff(table: Int, counts: List[Int], values: List[Int]) -> List[UInt8]:
    """A DHT table: its class / slot byte, the sixteen counts (`counts[l - 1]`), the values."""
    var out = List[UInt8]()
    out.append(UInt8(table))
    for l in range(16):
        out.append(UInt8(counts[l] if l < len(counts) else 0))
    for k in range(len(values)):
        out.append(UInt8(values[k]))
    return out^


def _jpeg_dct(precision: Int, dc_size: Int, scan: List[UInt8]) -> List[UInt8]:
    """The 8 x 8 baseline (8-bit) or extended (12-bit) frame of the fixture note."""
    var out: List[UInt8] = [0xFF, 0xD8]
    var dqt = List[UInt8](length=65, fill=UInt8(1))
    dqt[0] = 0
    _jseg(out, 0xDB, dqt^)
    var sof: List[UInt8] = [UInt8(precision), 0, 8, 0, 8, 1, 1, 0x11, 0]
    _jseg(out, 0xC0 if precision == 8 else 0xC1, sof^)
    var dc_counts: List[Int] = [1]
    var dc_values: List[Int] = [dc_size]
    var ac_counts: List[Int] = [1, 1]
    var ac_values: List[Int] = [0x07, 0x00]
    var dht = _jhuff(0x00, dc_counts, dc_values)
    dht.extend(_jhuff(0x10, ac_counts, ac_values))
    _jseg(out, 0xC4, dht^)
    var sos: List[UInt8] = [1, 1, 0x00, 0, 63, 0]
    _jseg(out, 0xDA, sos^)
    out.extend(scan.copy())
    out.append(UInt8(0xFF))
    out.append(UInt8(0xD9))
    return out^


def _jpeg_lossless() -> List[UInt8]:
    var out: List[UInt8] = [0xFF, 0xD8]
    var sof: List[UInt8] = [16, 0, 2, 0, 3, 1, 1, 0x11, 0]
    _jseg(out, 0xC3, sof^)
    var counts: List[Int] = [1, 1, 1]
    var values: List[Int] = [1, 2, 15]
    _jseg(out, 0xC4, _jhuff(0x00, counts, values))
    var sos: List[UInt8] = [1, 1, 0x00, 1, 0, 0]
    _jseg(out, 0xDA, sos^)
    var scan: List[UInt8] = [0xC0, 0x4A, 0xD6, 0xD7, 0xFF, 0xD9]
    out.extend(scan^)
    return out^


def _jpeg_ls() -> List[UInt8]:
    var out: List[UInt8] = [0xFF, 0xD8]
    var sof: List[UInt8] = [8, 0, 2, 0, 2, 1, 1, 0x11, 0]
    _jseg(out, 0xF7, sof^)
    var sos: List[UInt8] = [1, 1, 0, 0, 0, 0]
    _jseg(out, 0xDA, sos^)
    var scan: List[UInt8] = [0x8A, 0xD4, 0xFF, 0xD9]
    out.extend(scan^)
    return out^


def _decoded(var frame: List[UInt8], rows: Int, cols: Int, item: Int) raises -> List[Int]:
    """The frame decoded (jpeg_decode_frame) and read back as numbers."""
    var dst = List[UInt8](length=rows * cols * item, fill=UInt8(0))
    jpeg_decode_frame(Int(frame.unsafe_ptr()), len(frame), rows, cols, 1, item, String("MONOCHROME2"),
                      Int(dst.unsafe_ptr()), String("fixture"))
    _ = frame.unsafe_ptr()
    var out = List[Int]()
    for i in range(rows * cols):
        out.append(Int(dst[item * i]) | ((Int(dst[item * i + 1]) << 8) if item == 2 else 0))
    return out^


def _baseline_scan() -> List[UInt8]:
    var scan: List[UInt8] = [0x0F, 0xA0, 0x5F]
    return scan^


def test_jpeg_baseline_and_extended() raises:
    var row8: List[Int] = [111, 109, 106, 102, 98, 94, 91, 89]
    var got = _decoded(_jpeg_dct(8, 8, _baseline_scan()), 8, 8, 1)
    for i in range(64):
        _require(got[i] == row8[i % 8], "baseline 8-bit: libjpeg's islow IDCT of DC -224 and AC (0, 1) 64")
    var scan12: List[UInt8] = [0x7D, 0x01, 0x02]
    var row12: List[Int] = [3059, 3057, 3054, 3050, 3046, 3042, 3039, 3037]
    var got12 = _decoded(_jpeg_dct(12, 13, scan12), 8, 8, 2)
    for i in range(64):
        _require(got12[i] == row12[i % 8], "extended 12-bit: PASS1_BITS 1, centre 2048")


def test_jpeg_lossless() raises:
    var got = _decoded(_jpeg_lossless(), 2, 3, 2)
    for i in range(6):
        _require(got[i] == 300 + i, "lossless Process 14: predictor 1, the first sample from 2^15, row starts from Rb")


def test_jpeg_ls() raises:
    var want: List[Int] = [0, 5, 3, 4]
    var got = _decoded(_jpeg_ls(), 2, 2, 1)
    for i in range(4):
        _require(got[i] == want[i], "JPEG-LS: run, run interruption and two regular samples")


def _item(mut out: List[UInt8], var data: List[UInt8]):
    mi_append_u16(out, 0xFFFE)
    mi_append_u16(out, 0xE000)
    mi_append_u32(out, len(data))
    out.extend(data^)


def test_encapsulated_frames() raises:
    var f0: List[UInt8] = [0xFF, 0xD8, 0x01, 0x02]
    var f1: List[UInt8] = [0x03, 0x04, 0xFF, 0xD9]
    var f2: List[UInt8] = [0xFF, 0xD8, 0xFF, 0xD9]
    # with a Basic Offset Table: frame 0 the first two fragments (item offsets 0, 12), frame 1 the third (24)
    var bot = List[UInt8]()
    mi_append_u32(bot, 0)
    mi_append_u32(bot, 24)
    var value = List[UInt8]()
    _item(value, bot^)
    _item(value, f0.copy())
    _item(value, f1.copy())
    _item(value, f2.copy())
    mi_append_u16(value, 0xFFFE)
    mi_append_u16(value, 0xE0DD)
    mi_append_u32(value, 0)
    var spans = encap_frame_spans(Int(value.unsafe_ptr()), 0, len(value), 2, True, String("fixture"))
    _require(len(spans) == 2 and len(spans[0]) == 4 and spans[0][0] == 24 and spans[0][2] == 36,
             "the offset table's frame 0 holds the first two fragments")
    _require(len(spans[1]) == 2 and spans[1][0] == 48 and spans[1][1] == 4, "frame 1 the third")
    var joined = encap_frame_bytes(Int(value.unsafe_ptr()), spans[0])
    _require(len(joined) == 8 and joined[0] == 0xFF and joined[7] == 0xD9, "a frame's fragments joined in order")
    # without one: the frames end at the fragments ending with EOI
    var plain = List[UInt8]()
    _item(plain, List[UInt8]())
    _item(plain, f0^)
    _item(plain, f1^)
    _item(plain, f2^)
    mi_append_u16(plain, 0xFFFE)
    mi_append_u16(plain, 0xE0DD)
    mi_append_u32(plain, 0)
    var by_eoi = encap_frame_spans(Int(plain.unsafe_ptr()), 0, len(plain), 2, True, String("fixture"))
    _require(len(by_eoi) == 2 and len(by_eoi[0]) == 4 and by_eoi[0][0] == 16 and by_eoi[1][0] == 40,
             "without an offset table JPEG frames end at EOI")
    _ = value.unsafe_ptr()
    _ = plain.unsafe_ptr()


def _encap_pixels(var frame: List[UInt8]) -> List[UInt8]:
    """The encapsulated Pixel Data element of one frame: an empty offset table, one fragment, the delimiter."""
    if len(frame) % 2 == 1:
        frame.append(UInt8(0))
    var out = List[UInt8]()
    mi_append_u16(out, 0x7FE0)
    mi_append_u16(out, 0x0010)
    out.append(UInt8(79))  # "OB"
    out.append(UInt8(66))
    mi_append_u16(out, 0)
    mi_append_u32(out, 0xFFFFFFFF)
    _item(out, List[UInt8]())
    _item(out, frame^)
    mi_append_u16(out, 0xFFFE)
    mi_append_u16(out, 0xE0DD)
    mi_append_u32(out, 0)
    return out^


def _jpeg_slice(z: Int, instance: String, ts: String, var pixel_element: List[UInt8]) raises -> List[UInt8]:
    """A DICOM Part 10 slice of 8 x 8 unsigned 8-bit pixels in transfer syntax `ts` (its Pixel Data element given),
    position (0, 0, z), orientation (1, 0, 0, 0, 1, 0), spacing (0.5, 0.5), thickness 2."""
    var meta = List[UInt8]()
    var version: List[UInt8] = [0, 1]
    _el(meta, 0x0002, 0x0001, "OB", version^)
    _el(meta, 0x0002, 0x0002, "UI", mi_text_bytes("1.2.840.10008.5.1.4.1.1.7"))
    _el(meta, 0x0002, 0x0003, "UI", mi_text_bytes(instance))
    _el(meta, 0x0002, 0x0010, "UI", mi_text_bytes(ts))
    var head = List[UInt8](length=128, fill=UInt8(0))
    head.extend(mi_text_bytes("DICM"))
    var length = List[UInt8]()
    mi_append_u32(length, len(meta))
    _el(head, 0x0002, 0x0000, "UL", length^)
    head.extend(meta^)
    _el(head, 0x0008, 0x0008, "CS", mi_text_bytes("ORIGINAL\\PRIMARY"))
    _el(head, 0x0008, 0x0016, "UI", mi_text_bytes("1.2.840.10008.5.1.4.1.1.7"))
    _el(head, 0x0008, 0x0018, "UI", mi_text_bytes(instance))
    _el(head, 0x0018, 0x0050, "DS", mi_text_bytes("2"))
    _el(head, 0x0020, 0x000E, "UI", mi_text_bytes("1.2.3.7"))
    _el(head, 0x0020, 0x0011, "IS", mi_text_bytes("1"))
    _el(head, 0x0020, 0x0032, "DS", mi_text_bytes("0\\0\\" + String(z)))
    _el(head, 0x0020, 0x0037, "DS", mi_text_bytes("1\\0\\0\\0\\1\\0"))
    _el(head, 0x0028, 0x0002, "US", _us(1))
    _el(head, 0x0028, 0x0004, "CS", mi_text_bytes("MONOCHROME2"))
    _el(head, 0x0028, 0x0010, "US", _us(8))
    _el(head, 0x0028, 0x0011, "US", _us(8))
    _el(head, 0x0028, 0x0030, "DS", mi_text_bytes("0.5\\0.5"))
    _el(head, 0x0028, 0x0100, "US", _us(8))
    _el(head, 0x0028, 0x0101, "US", _us(8))
    _el(head, 0x0028, 0x0102, "US", _us(7))
    _el(head, 0x0028, 0x0103, "US", _us(0))
    head.extend(pixel_element^)
    return head^


def test_dicom_jpeg_series() raises:
    var root = _base("jpeg")
    mi_make_dirs(root)
    var a = mi_join(root, "a.dcm")
    var b = mi_join(root, "b.dcm")
    var ts = String("1.2.840.10008.1.2.4.50")
    mi_write_file(a, _jpeg_slice(2, "1.2.3.7.10", ts, _encap_pixels(_jpeg_dct(8, 8, _baseline_scan()))))
    mi_write_file(b, _jpeg_slice(0, "1.2.3.7.11", ts, _encap_pixels(_jpeg_dct(8, 8, _baseline_scan()))))
    var paths: List[String] = [a.copy(), b.copy()]
    var series = dicom_series(paths)
    var v = dicom_volume(series, False)
    _require(v.shape[0] == 2 and v.shape[1] == 8 and v.shape[2] == 8 and v.dtype_name == "uint8",
             "a two-slice 8 x 8 JPEG Baseline series reads as (2, 8, 8) uint8")
    var out = List[Int64](length=v.count(), fill=Int64(0))
    dicom_fill(series, v, Int(out.unsafe_ptr()))
    var row8: List[Int] = [111, 109, 106, 102, 98, 94, 91, 89]
    for i in range(128):
        _require(out[i] == Int64(row8[i % 8]), "each JPEG slice decoded once at the read")
    var labels = List[Int32](length=128, fill=Int32(0))
    for i in range(128):
        labels[i] = Int32(i % 5)
    var shape: List[Int] = [2, 8, 8]
    var target = mi_join(root, "out")
    var written = dicom_write(Int(labels.unsafe_ptr()), 2, shape, v.files, v.voxel_shape, target,
                              String("Mojolearn segmentation"))
    _ = len(labels)  # lane native-fix: named after the writer reads it by address (freed at its last named use)
    var w = dicom_open(written[0])
    _require(w.ts == "1.2.840.10008.1.2.1", "a JPEG source is written Explicit VR Little Endian")
    var again = dicom_series(written)
    var av = dicom_volume(again, False)
    var aout = List[Int64](length=av.count(), fill=Int64(0))
    dicom_fill(again, av, Int(aout.unsafe_ptr()))
    for i in range(128):
        _require(aout[i] == Int64(i % 5), "the labels written over a JPEG series read back")
    # JPEG 2000 is refused by name
    var j2k = mi_join(root, "j2k.dcm")
    mi_write_file(j2k, _jpeg_slice(0, "1.2.3.7.12", String("1.2.840.10008.1.2.4.90"),
                                   _encap_pixels(_jpeg_ls())))
    var refused = False
    try:
        _ = dicom_open(j2k)
    except error:
        refused = String(error).find("JPEG 2000 codec is not included") >= 0
    _require(refused, "a JPEG 2000 file is refused by name")
    for k in range(len(written)):
        _drop(written[k])
    _drop(a)
    _drop(b)
    _drop(j2k)
    try:
        rmdir(target)
        rmdir(root)
    except:
        pass


def test_qform_words() raises:
    var a = List[Float64](length=16, fill=0.0)
    a[0] = -2.0
    a[5] = 3.0
    a[10] = 4.0
    a[15] = 1.0
    a[3] = 1.0
    a[7] = 2.0
    a[11] = 3.0
    var q = mi_qform_words(a)
    _require(abs(q[0]) < 1e-12 and abs(q[1] - 1.0) < 1e-12 and abs(q[2]) < 1e-12,
             "diag(-1, 1, 1) with qfac -1 is the half turn about y: quaternion (0, 1, 0)")
    _require(q[3] == -1.0 and q[4] == 2.0 and q[5] == 3.0 and q[6] == 4.0, "qfac -1; zooms (2, 3, 4)")
    _require(q[7] == 1.0 and q[8] == 2.0 and q[9] == 3.0, "the qoffsets are the translation")


# ---- old-python-core r2 F5: AFNI BRIK / HEAD, and the CIFTI-2 / GIFTI refusals (medimg/formats_afni.mojo,
# medimg/formats_load.mojo). An AFNI dataset of two int16 sub-bricks over the light (2, 3, 2) volume, sub-brick t
# holding v(x, y, z) + 100 t; BRICK_FLOAT_FACS (0, 2): sub-brick 0 unscaled (factor 1), sub-brick 1 times 2;
# IJK_TO_DICOM_REAL diag(2, 3, 4) with origin (10, 20, 30), its first two rows negated (LPS to RAS+): diag(-2, -3, 4),
# translation (-10, -20, 30), orientation LPS. The HEAD is upper case, the BRIK gzipped beside it (`.BRIK.gz` found
# from `.HEAD`). Fault arm: medimg/sabotage/afni_ras_flip.patch (only the first row negated: test_afni_read fails).


def _afni_attr(kind: String, name: String, count: Int, values: String) -> String:
    return "\ntype = " + kind + "-attribute\nname = " + name + "\ncount = " + String(count) + "\n" + values + "\n"


def test_afni_read() raises:
    var head = _base("vol+orig.HEAD")
    var brik = _base("vol+orig.BRIK.gz")
    var text = _afni_attr("string", "BYTEORDER_STRING", 10, "'LSB_FIRST~")
    text += _afni_attr("integer", "BRICK_TYPES", 2, " 1 1")
    text += _afni_attr("integer", "DATASET_RANK", 8, " 3 2 0 0 0 0 0 0")
    text += _afni_attr("integer", "DATASET_DIMENSIONS", 5, " 2 3 2 0 0")
    text += _afni_attr("float", "DELTA", 3, " -2 3 4")
    text += _afni_attr("float", "TAXIS_FLOATS", 5, " 0 2.5 0 0 0")
    text += _afni_attr("float", "IJK_TO_DICOM_REAL", 12, " 2 0 0 10 0 3 0 20\n 0 0 4 30")
    text += _afni_attr("float", "BRICK_FLOAT_FACS", 2, " 0 2")
    mi_write_file(head, mi_text_bytes(text))
    var voxels = List[UInt8]()
    for t in range(2):
        for i in range(12):
            mi_append_u16(voxels, i + 100 * t)  # Fortran index i = x + 2 y + 6 z
    mi_write_file(brik, mi_gzip(voxels))
    var f = mi_open_volume(head)
    var v = nifti_volume(f, 2, True)
    _require(len(v.shape) == 4 and v.shape[0] == 2 and v.shape[1] == 2 and v.shape[2] == 2 and v.shape[3] == 3,
             "an AFNI dataset of two sub-bricks reads as (slices, 2 channels, 2, 3)")
    var out = List[Float32](length=v.count(), fill=Float32(0))
    nifti_fill(f, v, Int(out.unsafe_ptr()))
    for k in range(2):
        for c in range(2):
            for a in range(2):
                for b in range(3):
                    var want = Float32((1 + c) * (a + 2 * b + 6 * k + 100 * c))
                    _require(out[((k * 2 + c) * 2 + a) * 3 + b] == want,
                             "each sub-brick scaled by its own BRICK_FLOAT_FACS factor (0 meaning 1)")
    _require(v.affine[0] == -2.0 and v.affine[3] == -10.0 and v.affine[5] == -3.0 and v.affine[7] == -20.0
             and v.affine[10] == 4.0 and v.affine[11] == 30.0 and v.affine[15] == 1.0,
             "IJK_TO_DICOM_REAL with its first two rows negated is the RAS+ affine")
    _require(v.orientation[0] == "L" and v.orientation[1] == "P" and v.orientation[2] == "S",
             "AFNI's diag(2, 3, 4) in DICOM (LPS) order is LPS")
    _require(len(v.spacing) == 3 and v.spacing[0] == 2.0 and v.spacing[1] == 3.0 and v.spacing[2] == 4.0,
             "the zooms are |DELTA|")
    var refused = False
    try:
        _ = nifti_volume(f, 2, False)
    except error:
        refused = String(error).find("expected a 2-D or 3-D volume") >= 0
    _require(refused, "a mask read of a 4-D AFNI dataset is refused as the old reader refused it")
    # write_nifti from the AFNI image: a fresh NIfTI-1 header carrying the affine
    var labels = List[Int32](length=12, fill=Int32(0))
    for k in range(2):
        for a in range(2):
            for b in range(3):
                labels[(k * 2 + a) * 3 + b] = Int32(a + 2 * b + 6 * k)
    var shape: List[Int] = [2, 2, 3]
    var nii = _base("from_afni.nii")
    mi_write_labels(Int(labels.unsafe_ptr()), 2, shape, v.header, v.affine, v.spacing, v.order, v.voxel_shape, nii,
                    String("int16"))
    _ = labels^
    var n = nifti_open(nii)
    var nv = nifti_volume(n, 2, False)
    _require(nv.affine[0] == -2.0 and nv.affine[7] == -20.0 and nv.affine[11] == 30.0,
             "a NIfTI written from an AFNI image carries its affine")
    _drop(head)
    _drop(brik)
    _drop(nii)


def test_cifti_gifti_refused() raises:
    # a single-file NIfTI-2 (540-byte header, int16 (2, 3), vox_offset 544) whose intent code is 3001 (dense series)
    var path = _base("dense.nii")
    var h = List[UInt8](length=544, fill=UInt8(0))
    mi_put_u32(h, 0, 540, False)
    h[4] = UInt8(110)  # "n+2\0\r\n\032\n"
    h[5] = UInt8(43)
    h[6] = UInt8(50)
    h[8] = UInt8(13)
    h[9] = UInt8(10)
    h[10] = UInt8(26)
    h[11] = UInt8(10)
    mi_put_u16(h, 12, NII_INT16, False)
    mi_put_u16(h, 14, 16, False)
    var dims: List[Int] = [2, 2, 3, 1, 1, 1, 1, 1]
    for k in range(8):
        mi_put_u32(h, 16 + 8 * k, dims[k], False)
    mi_put_u32(h, 168, 544, False)
    mi_put_u32(h, 504, 3001, False)
    for i in range(6):
        mi_append_u16(h, i)
    mi_write_file(path, h)
    var refused = False
    try:
        _ = mi_open_volume(path)
    except error:
        refused = String(error).find("CIFTI-2") >= 0
    _require(refused, "a NIfTI-2 file with a CIFTI intent code is refused by name")
    var gii = _base("surface.gii")
    mi_write_file(gii, mi_text_bytes(String("<GIFTI/>")))
    refused = False
    try:
        _ = mi_open_volume(gii)
    except error:
        refused = String(error).find("GIFTI surface") >= 0
    _require(refused, "a GIFTI file is refused by name")
    _drop(path)
    _drop(gii)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
