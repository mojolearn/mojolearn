# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FREESURFER MGH / MGZ IN CORE (lane formats2, 2026-12-07; brief item 1): what the old mojolearn.adapters.medimage
read and wrote through nibabel's MGHImage (nibabel/freesurfer/mghformat.py), Python-free.

READ: `.mgh`, `.mgz` or `.mgh.gz` (gzip as nibabel's opener takes it), big-endian always. The header: version (1),
  dims[4] (width, height, depth, frames), type (0 uint8, 1 int32, 3 float32, 4 int16: nibabel's data_type_codes), dof,
  goodRASFlag, delta[3] (the voxel sizes), Mdc[3][3] (each row one voxel axis' direction cosines), Pxyz_c[3] (the
  centre's RAS); the voxels from byte 284 in Fortran order; then the optional footer's mrparams (TR, flip angle, TE,
  TI). goodRASFlag 0: nibabel's `_set_affine_default` (delta 1, Mdc [[-1, 0, 0], [0, 0, 1], [0, -1, 0]], Pxyz_c 0).
  The shape: dims, the fourth dropped when it is 1. No scaling. The affine: get_affine's MdcD = Mdc^T * delta (in
  float32, numpy's product of the two float32 fields), its translation Pxyz_c - MdcD . dims[:3] / 2 (float64). The
  zooms delta; the orientation aff2axcodes (RAS+). The `header` field: the file's 284 header bytes (with the default
  affine words when goodRASFlag was 0) then the 16 mrparams bytes: what write_nifti starts from for an MGH target.
WRITE (`mgh_header`): MGHImage(volume, affine, header) then set_data_dtype: dims and type from the labels and the dtype
  (uint8, int16, int32, float32; any other refused in nibabel's words); an MGH source's header kept (its affine is
  the image's: update_header changes nothing); any other source a fresh header (version 1, goodRASFlag 1, the source's
  zooms) whose affine words come from the affine (`_affine2header`: delta the column lengths, Mdc the columns divided
  by them, Pxyz_c affine . (shape / 2, 1)). No writer: array_to_file casts, clips and rounds (medimg/formats_scale.mojo,
  MI_WRITER_NONE). The footer: the source's mrparams (zeros for a fresh header).

CARE: once per file: one read, one inflate, one 90-byte header parse; the voxels are read where they lie in the file's
bytes (nifti_fill's body: no copy). State: none."""
from std.os.path import isfile
# contraction census (lane w95-census-d, 2026-12-14; cpc1-0018: mgh_affine 1/0, mgh_header 2/0): the products that feed
# an add or a subtract are pinned (two roundings, numpy's), and a halving that feeds one is the pinned product by 0.5
# (x / 2 and x * 0.5 are the same correctly rounded word); bits change on every column together (host, once per file)
from checks.numerics import pinned_mul_f64
from formats.formats_io import (
    mi_file_unzipped, mi_i16, mi_i32, mi_f32, mi_put_u16, mi_put_u32, mi_put_f32, mi_ends_with,
)
from formats.formats_nifti import (
    NiftiFile, NII_UINT8, NII_INT16, NII_INT32, NII_FLOAT32, nii_type_bytes, nii_type_name,
)
from formats.formats_orient import mi_zooms

comptime MGH_HEADER_BYTES = 284
comptime MGH_FOOTER_BYTES = 16
#: the `header` field of an MGH read: its header then its mrparams
comptime MGH_KEPT_BYTES = 300


def mgh_is_path(path: String) -> Bool:
    return mi_ends_with(path, ".mgh") or mi_ends_with(path, ".mgz") or mi_ends_with(path, ".mgh.gz")


def mgh_code(mgh_type: Int) -> Int:
    """The NIfTI datatype code of an MGH type (0: not an MGH type)."""
    if mgh_type == 0:
        return NII_UINT8
    if mgh_type == 1:
        return NII_INT32
    if mgh_type == 3:
        return NII_FLOAT32
    if mgh_type == 4:
        return NII_INT16
    return 0


def mgh_type_of(code: Int) -> Int:
    """The MGH type of a stored dtype (-1: MGH holds no such type)."""
    if code == NII_UINT8:
        return 0
    if code == NII_INT32:
        return 1
    if code == NII_FLOAT32:
        return 3
    if code == NII_INT16:
        return 4
    return -1


def _default_affine_words(mut h: List[UInt8]):
    """nibabel's `_set_affine_default`: goodRASFlag 1, delta 1, Mdc [[-1, 0, 0], [0, 0, 1], [0, -1, 0]], Pxyz_c 0."""
    mi_put_u16(h, 28, 1, True)
    for k in range(3):  # small-loop(delta)
        mi_put_f32(h, 30 + 4 * k, 1.0, True)
    var mdc: List[Float64] = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0]
    for k in range(9):  # small-loop(Mdc)
        mi_put_f32(h, 42 + 4 * k, mdc[k], True)
    for k in range(3):  # small-loop(Pxyz_c)
        mi_put_f32(h, 78 + 4 * k, 0.0, True)


def mgh_affine(h: List[UInt8]) -> List[Float64]:
    """MGHHeader.get_affine of an MGH header's bytes (module note), row-major 4 x 4."""
    var a = List[Float64](length=16, fill=0.0)
    a[15] = 1.0
    var dims = List[Float64](length=3, fill=0.0)
    for k in range(3):  # small-loop(dims[:3])
        dims[k] = Float64(mi_i32(h, 4 + 4 * k, True))
    for i in range(3):  # small-loop(MdcD = Mdc.T * delta)
        for j in range(3):  # small-loop(MdcD = Mdc.T * delta)
            var mdc = Float32(mi_f32(h, 42 + 4 * (3 * j + i), True))
            var delta = Float32(mi_f32(h, 30 + 4 * j, True))
            a[4 * i + j] = Float64(mdc * delta)
    for i in range(3):  # small-loop(the translation)
        var centre = 0.0
        for j in range(3):  # small-loop(MdcD . dims)
            centre += pinned_mul_f64(a[4 * i + j], dims[j])
        a[4 * i + 3] = mi_f32(h, 78 + 4 * i, True) - pinned_mul_f64(centre, 0.5)
    return a^


def mgh_open(path: String) raises -> NiftiFile:
    """The MGH file at `path` as the one voxel source (module note, READ)."""
    if not isfile(path):
        raise Error("FileNotFoundError: No such file or no access: '" + path + "'")
    var data = mi_file_unzipped(path)
    if len(data) < MGH_HEADER_BYTES:
        raise Error("EOFError: " + path + " ends inside its MGH header (" + String(len(data)) + " bytes)")
    if mi_i32(data, 0, True) != 1:
        raise Error("ValueError: nibabel.spatialimages.HeaderDataError: Unknown MGH version "
            + String(mi_i32(data, 0, True)) + " in " + path)
    var f = NiftiFile()
    f.pair = True
    f.big = True
    var mgh_type = mi_i32(data, 20, True)
    f.datatype = mgh_code(mgh_type)
    if f.datatype == 0:
        raise Error("TypeError: " + path + " stores MGH data type " + String(mgh_type) + "; nibabel reads 0 (uint8), "
            + "1 (int32), 3 (float32) and 4 (int16)")
    for k in range(4):  # small-loop(dims)
        var d = mi_i32(data, 4 + 4 * k, True)
        if d < 0:
            raise Error("ValueError: nibabel.spatialimages.HeaderDataError: negative dimension " + String(d))
        if k < 3 or d != 1:
            f.dims.append(d)
    var head = List[UInt8](capacity=MGH_KEPT_BYTES)
    for k in range(MGH_HEADER_BYTES):  # small-loop(the 284 header bytes)
        head.append(data[k])
    if mi_i16(head, 28, True) == 0:
        _default_affine_words(head)
    f.offset = MGH_HEADER_BYTES
    var need = f.voxel_count() * nii_type_bytes(f.datatype)
    if f.offset + need > len(data):
        raise Error("EOFError: Expected " + String(need) + " bytes, got " + String(max(len(data) - f.offset, 0))
            + " bytes from object")
    # the footer's mrparams (TR, flip angle, TE, TI) when the file holds them
    var footer = f.offset + need
    for k in range(MGH_FOOTER_BYTES):  # small-loop(the mrparams' 16 bytes)
        head.append(data[footer + k] if footer + k < len(data) else UInt8(0))
    for k in range(3):  # small-loop(the zooms: delta)
        f.pixdim[k + 1] = mi_f32(head, 30 + 4 * k, True)
    f.affine = mgh_affine(head)
    f.header_len = MGH_KEPT_BYTES
    f.head = head^
    f.body = data^
    return f^


def mgh_header(source: List[UInt8], from_mgh: Bool, affine: List[Float64], zooms: List[Float64],
               volume: List[Int], code: Int) raises -> List[UInt8]:
    """The 300 bytes (header, then mrparams) of an MGH file of `volume` voxels stored as `code` (module note, WRITE).
    `source` the like's MGH header bytes when `from_mgh`."""
    var mgh_type = mgh_type_of(code)
    if mgh_type < 0:
        raise Error("ValueError: nibabel.freesurfer.mghformat.MGHError: mgh does not support data type "
            + nii_type_name(code))
    var h = List[UInt8](length=MGH_KEPT_BYTES, fill=UInt8(0))
    if from_mgh and len(source) >= MGH_KEPT_BYTES:
        for k in range(MGH_KEPT_BYTES):  # small-loop(the source's header and mrparams)
            h[k] = source[k]
    else:
        mi_put_u32(h, 0, 1, True)
        _default_affine_words(h)
        for k in range(min(len(zooms), 3)):  # small-loop(set_zooms: delta)
            mi_put_f32(h, 30 + 4 * k, zooms[k], True)
    for k in range(4):  # small-loop(dims: the volume, padded with 1)
        mi_put_u32(h, 4 + 4 * k, volume[k] if k < len(volume) else 1, True)
    mi_put_u32(h, 20, mgh_type, True)
    if from_mgh and len(source) >= MGH_KEPT_BYTES:
        return h^
    # MGHImage.update_header: the affine differs from the fresh header's -> _affine2header
    var fresh = mgh_affine(h)
    var same = True
    for k in range(16):  # small-loop(numpy.allclose of two 4 x 4 affines)
        if not (abs(affine[k] - fresh[k]) <= 1e-8 + pinned_mul_f64(1e-5, abs(fresh[k]))):
            same = False
    if same:
        return h^
    var vox = mi_zooms(affine)
    var shape = List[Float64](length=3, fill=1.0)
    for k in range(min(len(volume), 3)):  # small-loop(the volume's first three axes)
        shape[k] = Float64(volume[k])
    for j in range(3):  # small-loop(delta, Mdc = affine[:3, :3] / voxelsize stored transposed)
        mi_put_f32(h, 30 + 4 * j, vox[j], True)
        for i in range(3):  # small-loop(one column)
            mi_put_f32(h, 42 + 4 * (3 * j + i), affine[4 * i + j] / vox[j], True)
    for i in range(3):  # small-loop(c_ras = affine . (shape / 2, 1))
        var c = affine[4 * i + 3]
        for j in range(3):  # small-loop(one row)
            c += pinned_mul_f64(pinned_mul_f64(affine[4 * i + j], shape[j]), 0.5)
        mi_put_f32(h, 78 + 4 * i, c, True)
    return h^
