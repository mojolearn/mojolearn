# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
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
fails)."""
from std.testing import TestSuite
from std.os import getenv, remove, listdir, rmdir
from std.ffi import external_call
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require as _require
from medimg.formats_io import (
    MiVolume, MI_OUT_F32, MI_OUT_I64, mi_write_file, mi_make_dirs, mi_join, mi_put_u16, mi_put_u32, mi_put_f32,
    mi_append_u16, mi_append_u32, mi_text_bytes,
)
from medimg.formats_nifti import nifti_open, nifti_volume, nifti_fill, nifti_write, NII_INT16, NII_UINT8
from medimg.formats_orient import mi_axcodes
from medimg.formats_dicom import (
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
    nifti_write(Int(as_i32.unsafe_ptr()), 2, v.shape, v.header, v.order, v.voxel_shape, out_path, NII_UINT8)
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


def _slice_bytes(z: Int, instance: String) -> List[UInt8]:
    """A DICOM Part 10 slice (Explicit VR Little Endian): 2 rows x 3 columns of uint16 10 z + i at position (0, 0, z),
    orientation (1, 0, 0, 0, 1, 0), spacing (0.5, 0.5), thickness 2, rescale slope 1 / intercept 0."""
    var meta = List[UInt8]()
    var version = List[UInt8]()
    version.append(UInt8(0))
    version.append(UInt8(1))
    _el(meta, 0x0002, 0x0001, "OB", version^)
    _el(meta, 0x0002, 0x0002, "UI", mi_text_bytes("1.2.840.10008.5.1.4.1.1.2"))
    _el(meta, 0x0002, 0x0003, "UI", mi_text_bytes(instance))
    _el(meta, 0x0002, 0x0010, "UI", mi_text_bytes("1.2.840.10008.1.2.1"))
    var out = List[UInt8](length=128, fill=UInt8(0))
    out.extend(mi_text_bytes("DICM"))
    var length = List[UInt8]()
    mi_append_u32(length, len(meta))
    _el(out, 0x0002, 0x0000, "UL", length^)
    out.extend(meta^)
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
    var pixels = List[UInt8]()
    for i in range(6):
        mi_append_u16(pixels, 10 * z + i)
    _el(out, 0x7FE0, 0x0010, "OW", pixels^)
    return out^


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
