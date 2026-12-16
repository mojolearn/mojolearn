# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WRITE_NIFTI IN CORE, EVERY TARGET (lane formats2, 2026-12-07; brief items 3 and 4): what
bindings/mojolearn/adapters/medimage.py `write_nifti` did through nibabel -
`image = like._image_class(volume, like.affine, like.header)`, `image.header.set_data_dtype(dtype)`,
`nibabel.save(image, path)` - Python-free. (core-formats wrote the NIfTI single-file case and refused labels out of
the stored range; this file takes over the write and does what nibabel does.)

THE TARGET (nibabel.save): the image's own class when the path's extension is one of its own, else the first class
  that takes the extension, converted from the image (from_image -> header_class.from_header):
    .nii, .nii.gz            NIfTI single: a NIfTI source's header (version 1 or 2, its extensions), any other source
                             a NIfTI-1 header converted from it
    .hdr, .img (maybe .gz)   an Analyze source: an SPM2 Analyze pair (medimg/formats_analyze.mojo, its `.mat`); a
                             NIfTI source: a pair of its version; any other source: a NIfTI-1 pair
    .mgh, .mgz, .mgh.gz      MGH (medimg/formats_mgh.mojo)
    .par, .rec               refused: nibabel has no PAR/REC writer
    anything else            nibabel's "Cannot work out file type".
THE SOURCE'S CLASS is read from the `header` bytes the read kept (mi_header_class): a NIfTI-1 (348, magic n+1 / ni1),
  NIfTI-2 (540), Analyze (348 without a NIfTI magic), MGH (300: version 1 big-endian), PAR (the PAR text), MINC (the
  five bytes "MINC1" / "MINC2" of medimg/formats_minc.mojo, lane hdf5), AFNI (a HEAD file's text, its first word
  "type": medimg/formats_afni.mojo).
A NIFTI HEADER CONVERTED from another class (Nifti1Header.from_header): a fresh header (sizeof 348, pixdim 1, scl NaN,
  magic), an Analyze source's fields of the same name copied by value (data_type, db_name, extents, session_error,
  regular, pixdim, cal_max, cal_min, glmax, glmin, descrip, aux_file), a PAR source's descr and xyzt_units
  (PARRECHeader.as_analyze_map), then the dtype, the shape and the source's zooms; then update_header: when the
  affine is not numpy-allclose to the header's base affine (shape_zoom_affine, x flipped), set_sform(affine,
  'aligned') and set_qform(affine, 'unknown') (formats_orient mi_qform_words: the quaternion, qfac, zooms, offsets).
THE VOXELS (medimg/formats_scale.mojo): NIfTI under the slope-and-intercept writer (scl_slope / scl_inter written:
  1 / 0 when nothing is scaled), Analyze under the slope writer, MGH with none; in the header's byte order, from byte
  vox_offset (a single file: the header, its four extension-flag bytes and its extensions) or byte 0 of the image file
  (a pair); a `.gz` target gzipped (level 1, nibabel's).

CARE: once per call: one layout, one plan (one parallel range pass only when the rule needs it), one parallel pass
writing every voxel straight into the file's bytes, one deflate per gzipped file. State: none."""
from std.math import isfinite
from std.memory import bitcast
from checks.numerics import pinned_mul_f64
from core.member_schema_text import schema_repr_text
from formats.formats_io import (
    mi_write_file, mi_gzip, mi_ends_with, mi_ascii, mi_i32, mi_i16, mi_f32, mi_put_u16, mi_put_u32, mi_put_u64,
    mi_put_f32, mi_put_f64, mi_text_bytes,
)
from formats.formats_nifti import (
    NII_FLOAT32, nii_type_bytes, nii_dtype_code, mi_is_pair_path, mi_pair_paths, mi_unknown,
)
from formats.formats_scale import (
    MiLayout, MiStore, mi_label_layout, mi_store_plan, mi_store_voxels, MI_WRITER_NONE, MI_WRITER_SLOPE,
    MI_WRITER_SLOPE_INTER,
)
from formats.formats_orient import mi_qform_words
from formats.formats_mgh import mgh_is_path, mgh_header, MGH_HEADER_BYTES, MGH_KEPT_BYTES
from formats.formats_analyze import analyze_header, analyze_mat_bytes, analyze_mat_path
from formats.formats_parrec import parrec_is_path, parrec_descr
from formats.formats_afni import afni_is_head_text

comptime MI_HDR_NONE = 0
comptime MI_HDR_NIFTI1 = 1
comptime MI_HDR_NIFTI2 = 2
comptime MI_HDR_ANALYZE = 3
comptime MI_HDR_MGH = 4
comptime MI_HDR_PARREC = 5
#: lane hdf5: a MINC1 / MINC2 source (nibabel's MincHeader: a NIfTI header converted from it is a fresh one with the
#: source's zooms, as Nifti1Header.from_header of a header that is not Analyze-like)
comptime MI_HDR_MINC = 6
#: old-python-core r2 F5: an AFNI source (nibabel's AFNIHeader, not Analyze-like: converted as MINC is)
comptime MI_HDR_AFNI = 7

comptime _NAN = 0x7FF8000000000000


def mi_header_class(h: List[UInt8]) -> Int:
    """The class of the image whose `header` bytes a read kept (module note, THE SOURCE'S CLASS)."""
    if len(h) >= 348:
        var le = mi_i32(h, 0, False)
        var be = mi_i32(h, 0, True)
        if le == 348 or be == 348:
            var magic = mi_ascii(h, 344, 4)
            if magic == "n+1" or magic == "ni1":
                return MI_HDR_NIFTI1
            return MI_HDR_ANALYZE
        if (le == 540 or be == 540) and len(h) >= 540:
            return MI_HDR_NIFTI2
    if len(h) == MGH_KEPT_BYTES and mi_i32(h, 0, True) == 1:
        return MI_HDR_MGH
    if len(h) > 0 and Int(h[0]) == 35:  # "#": a PAR file's first line
        return MI_HDR_PARREC
    if len(h) == 5 and mi_ascii(h, 0, 4) == "MINC":  # lane hdf5: medimg/formats_minc.mojo's "MINC1" / "MINC2"
        return MI_HDR_MINC
    if afni_is_head_text(h):  # old-python-core r2 F5: an AFNI dataset's HEAD text
        return MI_HDR_AFNI
    return MI_HDR_NONE


def _allclose16(a: List[Float64], b: List[Float64]) -> Bool:
    for k in range(16):  # small-loop(numpy.allclose of two 4 x 4 affines)
        # contraction census (lane w95-census-d, 2026-12-14; cpc1-0018: _nifti1_from 7/0 with mi_qform_words): numpy's
        # tolerance rounds the product, then adds: the pinned product (bits of the written header change together)
        if not (abs(a[k] - b[k]) <= 1e-8 + pinned_mul_f64(1e-5, abs(b[k]))):
            return False
    return True


def _nifti1_from(cls: Int, source: List[UInt8], affine: List[Float64], zooms: List[Float64],
                 volume: List[Int]) raises -> List[UInt8]:
    """A NIfTI-1 header converted from a non-NIfTI source (module note, A NIFTI HEADER CONVERTED), little-endian."""
    var h = List[UInt8](length=352, fill=UInt8(0))
    mi_put_u32(h, 0, 348, False)
    for k in range(8):  # small-loop(pixdim: 1)
        mi_put_f32(h, 76 + 4 * k, 1.0, False)
    mi_put_f32(h, 112, bitcast[DType.float64](UInt64(_NAN)), False)
    mi_put_f32(h, 116, bitcast[DType.float64](UInt64(_NAN)), False)
    if cls == MI_HDR_ANALYZE:
        var big = mi_i32(source, 0, False) != 348
        for k in range(4, 32):  # small-loop(data_type, db_name: text)
            h[k] = source[k]
        mi_put_u32(h, 32, mi_i32(source, 32, big), False)
        mi_put_u16(h, 36, mi_i16(source, 36, big), False)
        h[38] = source[38]
        for k in range(8):  # small-loop(pixdim)
            mi_put_f32(h, 76 + 4 * k, mi_f32(source, 76 + 4 * k, big), False)
        mi_put_f32(h, 124, mi_f32(source, 124, big), False)
        mi_put_f32(h, 128, mi_f32(source, 128, big), False)
        mi_put_u32(h, 140, mi_i32(source, 140, big), False)
        mi_put_u32(h, 144, mi_i32(source, 144, big), False)
        for k in range(148, 252):  # small-loop(descrip, aux_file: text)
            h[k] = source[k]
    elif cls == MI_HDR_PARREC:
        var mapped = parrec_descr(source)
        var d = mi_text_bytes(mapped[0])
        for k in range(min(len(d), 80)):  # small-loop(descrip)
            h[148 + k] = d[k]
        h[123] = UInt8(mapped[1])
    # set_zooms(source zooms)
    for k in range(min(len(zooms), 3)):  # small-loop(pixdim[1..3])
        mi_put_f32(h, 80 + 4 * k, zooms[k], False)
    h[344] = UInt8(110)  # "n+1\0"
    h[345] = UInt8(43)
    h[346] = UInt8(49)
    h[347] = UInt8(0)
    # update_header: the affine against the header's base affine (shape_zoom_affine, x flipped)
    var base = List[Float64](length=16, fill=0.0)
    base[15] = 1.0
    for k in range(3):  # small-loop(the three axes; 1 for a missing one)
        var n = Float64(volume[k]) if k < len(volume) else 1.0
        var z = mi_f32(h, 80 + 4 * k, False) if k < len(volume) else 1.0
        if k == 0:
            z = -z
        base[5 * k] = z
        base[4 * k + 3] = -((n - 1.0) / 2.0) * z
    if _allclose16(affine, base):
        return h^
    # set_sform(affine, 'aligned'), then set_qform(affine, 'unknown')
    mi_put_u16(h, 254, 2, False)
    for k in range(12):  # small-loop(srow_x, srow_y, srow_z)
        mi_put_f32(h, 280 + 4 * k, affine[k], False)
    var q = mi_qform_words(affine)
    mi_put_u16(h, 252, 0, False)
    mi_put_f32(h, 256, q[0], False)
    mi_put_f32(h, 260, q[1], False)
    mi_put_f32(h, 264, q[2], False)
    mi_put_f32(h, 76, q[3], False)
    for k in range(3):  # small-loop(pixdim[1..3] = the affine's zooms; the qoffsets)
        mi_put_f32(h, 80 + 4 * k, q[4 + k], False)
        mi_put_f32(h, 268 + 4 * k, q[7 + k], False)
    return h^


def _put_file(path: String, gz: Bool, data: List[UInt8]) raises:
    if gz:
        mi_write_file(path, mi_gzip(data))
    else:
        mi_write_file(path, data)


def _nifti_files(labels: Int, label_dtype: Int, lay: MiLayout, header: List[UInt8], path: String, pair: Bool,
                 code: Int) raises:
    """A NIfTI file (single) or pair from a NIfTI header (module note, THE VOXELS)."""
    var item = nii_type_bytes(code)
    var le = mi_i32(header, 0, False)
    var big = not (le == 348 or le == 540)
    var size = mi_i32(header, 0, big)
    var plan = mi_store_plan(labels, label_dtype, lay.count, code, MI_WRITER_SLOPE_INTER)
    var head = header.copy()
    var nd = len(lay.volume)
    if size == 348:
        # a pair's header (348 bytes, no extension flag) gains the single file's four flag bytes
        if len(head) < 352:
            head.resize(352, UInt8(0))
        mi_put_u16(head, 40, nd, big)
        for k in range(7):  # small-loop(dim[1..7])
            mi_put_u16(head, 42 + 2 * k, lay.volume[k] if k < nd else 1, big)
        mi_put_u16(head, 70, code, big)
        mi_put_u16(head, 72, 8 * item, big)
        mi_put_f32(head, 108, 0.0 if pair else Float64(len(head)), big)
        mi_put_f32(head, 112, plan.slope, big)
        mi_put_f32(head, 116, plan.inter, big)
        head[344] = UInt8(110)  # "n+1\0" a single file, "ni1\0" a pair
        head[345] = UInt8(105) if pair else UInt8(43)
        head[346] = UInt8(49)
        head[347] = UInt8(0)
    else:
        if len(head) < 544:
            head.resize(544, UInt8(0))
        mi_put_u16(head, 12, code, big)
        mi_put_u16(head, 14, 8 * item, big)
        mi_put_u64(head, 16, UInt64(nd), big)
        for k in range(7):  # small-loop(dim[1..7])
            mi_put_u64(head, 24 + 8 * k, UInt64(lay.volume[k] if k < nd else 1), big)
        mi_put_u64(head, 168, UInt64(0 if pair else len(head)), big)
        mi_put_f64(head, 176, plan.slope, big)
        mi_put_f64(head, 184, plan.inter, big)
        head[4] = UInt8(110)  # "n+2\0\r\n\032\n" a single file, "ni2..." a pair
        head[5] = UInt8(105) if pair else UInt8(43)
        head[6] = UInt8(50)
    var gz = mi_ends_with(path, ".gz")
    if not pair:
        var offset = len(head)
        var data = head^
        data.resize(offset + lay.count * item, UInt8(0))
        mi_store_voxels(labels, label_dtype, lay, Int(data.unsafe_ptr()) + offset, code, big, plan)
        _put_file(path, gz, data)
        _ = data.unsafe_ptr()
        return
    # a pair: the header file is the header (and, when it has them, its extension flag and extensions)
    var keep = size
    if len(head) > size + 4 and Int(head[size]) != 0:
        keep = len(head)
    var hdr = List[UInt8](capacity=keep)
    for k in range(keep):  # small-loop(the header's bytes)
        hdr.append(head[k])
    var body = List[UInt8](unsafe_uninit_length=lay.count * item)  # unfilled: mi_store_voxels writes every voxel
    mi_store_voxels(labels, label_dtype, lay, Int(body.unsafe_ptr()), code, big, plan)
    var paths = mi_pair_paths(path)
    _put_file(paths[0], gz, hdr)
    _put_file(paths[1], gz, body)
    _ = body.unsafe_ptr()


def mi_write_labels(labels: Int, label_dtype: Int, dims: List[Int], header: List[UInt8], affine: List[Float64],
                    zooms: List[Float64], order: List[Int], voxel_shape: List[Int], path: String,
                    dtype_text: String) raises:
    """`write_nifti`'s file(s) (module note). `labels` the (n_slices, height, width) array at its address (or
    (n_slices, 1, height, width)), `label_dtype` its MEMBER dtype (I32 2, I64 3, U8 4, F32 0, F64 1); `header`,
    `affine`, `zooms` (the read's spacing), `order`, `voxel_shape` the image's RESULT fields."""
    var lay = mi_label_layout(dims, order, voxel_shape)
    var code = nii_dtype_code(dtype_text)
    var cls = mi_header_class(header)
    if cls == MI_HDR_NONE:
        raise Error("TypeError: write_nifti: like is not an image read from a NIfTI file (it holds no header)")
    if len(affine) != 16:  # every converter below reads 16 words unchecked
        raise Error("TypeError: write_nifti: like's affine holds " + String(len(affine)) + " values, not a 4 x 4")
    var gz = mi_ends_with(path, ".gz")
    if mi_ends_with(path, ".nii") or mi_ends_with(path, ".nii.gz"):
        if cls == MI_HDR_NIFTI1 or cls == MI_HDR_NIFTI2:
            _nifti_files(labels, label_dtype, lay, header, path, False, code)
        else:
            _nifti_files(labels, label_dtype, lay, _nifti1_from(cls, header, affine, zooms, lay.volume), path, False,
                         code)
        return
    if mi_is_pair_path(path):
        if cls == MI_HDR_ANALYZE:
            var plan = mi_store_plan(labels, label_dtype, lay.count, code, MI_WRITER_SLOPE)
            var hdr = analyze_header(header, affine, lay.volume, code, plan.slope)
            var big = mi_i32(hdr, 0, False) != 348
            # unfilled: mi_store_voxels writes every voxel
            var body = List[UInt8](unsafe_uninit_length=lay.count * nii_type_bytes(code))
            mi_store_voxels(labels, label_dtype, lay, Int(body.unsafe_ptr()), code, big, plan)
            var paths = mi_pair_paths(path)
            _put_file(paths[0], gz, hdr)
            _put_file(paths[1], gz, body)
            _put_file(analyze_mat_path(paths[0]), gz, analyze_mat_bytes(affine))
            _ = body.unsafe_ptr()
        elif cls == MI_HDR_NIFTI1 or cls == MI_HDR_NIFTI2:
            _nifti_files(labels, label_dtype, lay, header, path, True, code)
        else:
            _nifti_files(labels, label_dtype, lay, _nifti1_from(cls, header, affine, zooms, lay.volume), path, True,
                         code)
        return
    if mgh_is_path(path):
        var hdr = mgh_header(header, cls == MI_HDR_MGH, affine, zooms, lay.volume, code)
        var plan = mi_store_plan(labels, label_dtype, lay.count, code, MI_WRITER_NONE)
        var item = nii_type_bytes(code)
        # unfilled: the header, every voxel and the footer are written below
        var data = List[UInt8](
            unsafe_uninit_length=MGH_HEADER_BYTES + lay.count * item + (MGH_KEPT_BYTES - MGH_HEADER_BYTES))
        for k in range(MGH_HEADER_BYTES):  # small-loop(the header)
            data[k] = hdr[k]
        mi_store_voxels(labels, label_dtype, lay, Int(data.unsafe_ptr()) + MGH_HEADER_BYTES, code, True, plan)
        var footer = MGH_HEADER_BYTES + lay.count * item
        for k in range(MGH_KEPT_BYTES - MGH_HEADER_BYTES):  # small-loop(the mrparams footer)
            data[footer + k] = hdr[MGH_HEADER_BYTES + k]
        _put_file(path, gz or mi_ends_with(path, ".mgz"), data)
        _ = data.unsafe_ptr()
        return
    if parrec_is_path(path):
        raise Error("NotImplementedError: nibabel writes no PAR/REC files; write the labels to a .nii, .nii.gz, "
            + ".hdr / .img or .mgz path (" + schema_repr_text(path) + ")")
    raise mi_unknown(path)
