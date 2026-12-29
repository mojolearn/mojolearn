# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ANALYZE 7.5 IN CORE (lane formats2, 2026-12-07; brief item 1): what the old mojolearn.adapters.medimage read and
wrote through nibabel for a `.hdr` / `.img` pair that is not NIfTI, Python-free. nibabel.load tries Nifti1Pair and
Nifti2Pair first (magic "ni1" / "ni2": medimg/formats_nifti.mojo), then Spm2AnalyzeImage, whose header is any 348-byte
header (either byte order) without a NIfTI magic; a 348-byte `.hdr` with the single-file magic "n+1" is taken by
Spm99AnalyzeImage (no intercept, no cal / gl scale). Each file of the pair may be gzipped.

READ (nibabel/analyze.py, spm99analyze.py, spm2analyze.py):
  the voxels: dim[1 .. dim[0]] in Fortran order, datatype 2 uint8, 4 int16, 8 int32, 16 float32, 64 float64 (binary,
    complex and RGB refused by name), from int(vox_offset) of the `.img` file;
  the scaling (Spm2's get_slope_inter): scl_slope (funused1) finite and non-zero -> that slope and scl_inter
    (funused2; 0 when not finite: SPM99 none); else, SPM2 only, glmax - glmin and cal_max - cal_min both non-zero ->
    slope (cal_max - cal_min) / (glmax - glmin), intercept cal_min - slope * glmin, in float64 (`wide`: the read is
    float64 then, as numpy promotes a Python float); else none;
  the affine: get_origin_affine: zooms pixdim[1..3] with x flipped, the origin (originator's first three int16) minus
    1 when it is non-zero and inside (-dims, 2 dims), else the volume's centre (dims - 1) / 2; translation -origin *
    zooms. A `.mat` file beside the pair (SPM's affine; `.mat.gz` beside gzipped files) overrides it: its "mat"
    (its first 4 x 4 when 3-D) or else "M" flipped in x, then times to_111 (the MATLAB 1-based voxel); an empty file is
    ignored; a file with neither is refused in nibabel's words. The `.mat` is MATLAB v5 (miMATRIX, miCOMPRESSED by the
    archive slot's zlib) or v4 (scipy.io.loadmat's two readers), or v7.3, an HDF5 file (`_mat73_find`; loadmat asks
    for an HDF5 reader there).
  the zooms pixdim[1 .. min(ndim, 3)], the orientation aff2axcodes (RAS+), the `header` field the 348 header bytes.
WRITE (Spm2AnalyzeImage.to_file_map; reached for an Analyze source written to a `.hdr` / `.img` path): the source's
  header with dim, datatype and bitpix from the labels and the dtype (uint8, int16, int32, float32, float64; else
  refused in nibabel's words), vox_offset 0, scl_slope the writer's slope (SlopeArrayWriter: SPM writes no intercept,
  funused2 is left as the source had it), the zooms set from the affine when it is not the header's own origin affine
  (update_header -> SpatialImage._affine2header); the voxels from byte 0 of the `.img`; and always the `.mat` beside
  them, MATLAB v4 (scipy.io.savemat(..., format='4')): "M" = diag(-1, 1, 1, 1) . affine . from_111 and "mat" =
  affine . from_111.

CARE: once per file: one read (and inflate) of the header, the image and the `.mat`; the voxels are read where they lie
in the image file's bytes. State: none."""
from std.os.path import isfile
from std.math import isfinite
# contraction census (lane w95-census-d, 2026-12-14; cpc1-0018: analyze_parse 1/0, analyze_header 2/0): the products
# that feed an add or a subtract are pinned (two roundings, numpy's), bits change on every column together
from checks.numerics import pinned_mul_f64
from core.checked_size import checked_mul
from core.memory_room import memory_room
from formats.formats_io import (
    mi_file_unzipped, mi_file_bytes, mi_is_gzip, mi_gunzip, mi_inflate, mi_ascii, mi_ends_with, mi_u16, mi_u32,
    mi_i16, mi_i32, mi_f32, mi_f64, mi_u64, mi_put_u16, mi_put_u32, mi_put_f32, mi_append_u32, mi_text_bytes,
)
from formats.formats_nifti import (
    NiftiFile, NII_UINT8, NII_INT16, NII_INT32, NII_FLOAT32, NII_FLOAT64, nii_type_bytes, nii_type_name, mi_swap_ext,
    mi_unknown, mi_offset_of,
)
from formats.formats_orient import mi_zooms
from formats.hdf5_file import H5_UNDEF, h5_from_bytes
from formats.hdf5_read import h5_object, h5_path, h5_attributes, h5_find_attr
from formats.hdf5_data import h5_read_data, h5_attr_data, h5_f64_values, h5_texts, h5_is_text
from core.member_schema_text import schema_repr_text
from std.memory import bitcast


def analyze_type_ok(code: Int) -> Bool:
    return code == NII_UINT8 or code == NII_INT16 or code == NII_INT32 or code == NII_FLOAT32 or code == NII_FLOAT64


def analyze_is_spm99(h: List[UInt8]) -> Bool:
    """A 348-byte header with the single-file magic in a `.hdr`: nibabel's Spm99AnalyzeImage (module note)."""
    return len(h) >= 348 and mi_ascii(h, 344, 4) == "n+1"


def analyze_mat_path(header_path: String) -> String:
    """The SPM `.mat` file beside a pair (`.mat.gz` beside a gzipped header)."""
    if mi_ends_with(header_path, ".hdr.gz"):
        return mi_swap_ext(header_path, ".hdr.gz", ".mat.gz")
    if mi_ends_with(header_path, ".hdr.bz2"):
        return mi_swap_ext(header_path, ".hdr.bz2", ".mat.bz2")
    if mi_ends_with(header_path, ".hdr.zst"):
        return mi_swap_ext(header_path, ".hdr.zst", ".mat.zst")
    return mi_swap_ext(header_path, ".hdr", ".mat")


def analyze_origin_affine(h: List[UInt8], big: Bool, dims: List[Int]) -> List[Float64]:
    """Spm99AnalyzeHeader.get_origin_affine of a header (module note)."""
    var a = List[Float64](length=16, fill=0.0)
    a[15] = 1.0
    var zooms = List[Float64](length=3, fill=0.0)
    var d = List[Float64](length=3, fill=0.0)
    var origin = List[Float64](length=3, fill=0.0)
    var any = False
    var inside = True
    for k in range(3):  # small-loop(the three axes)
        zooms[k] = mi_f32(h, 80 + 4 * k, big)
        d[k] = Float64(mi_i16(h, 42 + 2 * k, big))
        origin[k] = Float64(mi_i16(h, 253 + 2 * k, big))
        if origin[k] != 0.0:
            any = True
        if not (origin[k] > -d[k] and origin[k] < d[k] * 2.0):
            inside = False
    zooms[0] = -zooms[0]
    for k in range(3):  # small-loop(the three axes)
        var o = origin[k] - 1.0 if any and inside else (d[k] - 1.0) / 2.0
        a[5 * k] = zooms[k]
        a[4 * k + 3] = -o * zooms[k]
    _ = dims
    if any and inside:
        # numpy: -(origin - 1) is int16, times the float32 zooms gives float32 (the centre's (dims - 1) / 2.0 is
        # float64 and keeps the float64 product). The float64 product of an int16 and a float32 is exact, so its
        # rounding to float32 is numpy's float32 product.
        for k in range(3):  # small-loop(the three axes)
            a[4 * k + 3] = Float64(Float32(a[4 * k + 3]))
    return a^


# ---- the SPM .mat file (MATLAB v4 / v5): the one 4 x 4 double variable SPM stores


struct _MatVar(Movable):
    var found: Bool
    var dims: List[Int]
    var values: List[Float64]

    def __init__(out self):
        self.found = False
        self.dims = List[Int]()
        self.values = List[Float64]()


@always_inline
def _mi_number(data: List[UInt8], at: Int, mi_type: Int, big: Bool) -> Float64:
    """One stored number of a MATLAB v5 numeric type as float64."""
    if mi_type == 1:
        var v = Int(data[at])
        return Float64(v - 256 if v >= 128 else v)
    if mi_type == 2:
        return Float64(Int(data[at]))
    if mi_type == 3:
        return Float64(mi_i16(data, at, big))
    if mi_type == 4:
        return Float64(mi_u16(data, at, big))
    if mi_type == 5:
        return Float64(mi_i32(data, at, big))
    if mi_type == 6:
        return Float64(mi_u32(data, at, big))
    if mi_type == 7:
        return mi_f32(data, at, big)
    if mi_type == 12:
        return Float64(bitcast[DType.int64](mi_u64(data, at, big)))
    if mi_type == 13:
        return Float64(mi_u64(data, at, big))
    return mi_f64(data, at, big)


def _mi_size(mi_type: Int) -> Int:
    if mi_type == 1 or mi_type == 2:
        return 1
    if mi_type == 3 or mi_type == 4:
        return 2
    if mi_type == 5 or mi_type == 6 or mi_type == 7:
        return 4
    return 8


def _mat5_matrix(data: List[UInt8], start: Int, end: Int, big: Bool, name: String) raises -> _MatVar:
    """An miMATRIX element's sub-elements (flags, dims, name, real part): the variable when its name is `name`."""
    var out = _MatVar()
    var p = start
    var index = 0
    var var_name = String("")
    while p + 8 <= end:  # small-loop(a matrix's sub-elements: four for a real array)
        var w0 = mi_u32(data, p, big)
        var mi_type = w0 & 0xFFFF
        var nbytes = w0 >> 16
        var at = p + 4
        var next = p + 8
        if nbytes == 0:
            mi_type = w0
            nbytes = mi_u32(data, p + 4, big)
            at = p + 8
            next = p + 8 + ((nbytes + 7) // 8) * 8
        elif nbytes > 4:
            # MATLAB 5 small data element: at most four bytes packed beside the tag
            raise Error("ValueError: the .mat file holds a malformed small data element")
        # every sub-element's bytes inside its matrix (the reads below index the file's bytes unchecked)
        if at + nbytes > end:
            raise Error("ValueError: the .mat file's matrix element runs past its end")
        if index == 1:
            var k = 0
            while k + 4 <= nbytes:  # small-loop(the dimensions)
                out.dims.append(mi_i32(data, at + k, big))
                k += 4
        elif index == 2:
            var_name = mi_ascii(data, at, nbytes)
            if var_name != name:
                return out^
        elif index == 3:
            var size = _mi_size(mi_type)
            var k = 0
            while k + size <= nbytes:  # small-loop(a 4 x 4 (x n) matrix's values)
                out.values.append(_mi_number(data, at + k, mi_type, big))
                k += size
            out.found = True
            return out^
        index += 1
        p = next
    return out^


def _mat5_find(data: List[UInt8], start: Int, end: Int, big: Bool, name: String, nested: Bool) raises -> _MatVar:
    """The file's top-level data elements (`nested` True: the bytes of one miCOMPRESSED element)."""
    var p = start
    while p + 8 <= end:  # driver-loop: over the file's top-level data elements (a few variables)
        var mi_type = mi_u32(data, p, big)
        var nbytes = mi_u32(data, p + 4, big)
        if p + 8 + nbytes > end:
            raise Error("ValueError: the .mat file's data element runs past the end of the file")
        if mi_type == 15:
            # SAFE INPUT (w462, 2026-12-17): MATLAB compresses top-level variables only; a compressed element inside a
            # compressed one is refused, so a deflate stream that inflates to itself (a quine) cannot recurse for ever
            if nested:
                raise Error("ValueError: the .mat file holds a compressed element inside a compressed element")
            var inner = mi_inflate(_slice(data, p + 8, nbytes), 0, 15, String("the .mat file"))
            var found = _mat5_find(inner, 0, len(inner), big, name, True)
            if found.found:
                return found^
            p += 8 + nbytes
            continue
        if mi_type == 14:
            var found = _mat5_matrix(data, p + 8, p + 8 + nbytes, big, name)
            if found.found:
                return found^
        p += 8 + ((nbytes + 7) // 8) * 8
    return _MatVar()


def _slice(data: List[UInt8], start: Int, count: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=max(count, 0))
    for k in range(start, min(start + count, len(data))):  # small-loop(one compressed variable's bytes)
        out.append(data[k])
    return out^


def _mat4_find(data: List[UInt8], name: String) raises -> _MatVar:
    """scipy's MAT v4 reader: each variable a 20-byte header (MOPT, mrows, ncols, imagf, namlen), its name, then its
    values column-major (MOPT's P: 0 float64, 1 float32, 2 int32, 3 int16, 4 uint16, 5 uint8)."""
    var p = 0
    while p + 20 <= len(data):  # driver-loop: over the file's variables (two for SPM's M and mat)
        var mopt = mi_i32(data, p, False)
        var big = False
        if mopt < 0 or mopt > 5000:
            mopt = mi_i32(data, p, True)
            big = True
        var precision = (mopt % 100) // 10
        var rows = mi_i32(data, p + 4, big)
        var cols = mi_i32(data, p + 8, big)
        var imagf = mi_i32(data, p + 12, big)
        var namlen = mi_i32(data, p + 16, big)
        # the header's sizes from the file checked before use: a negative or oversized one would read past the file
        # or move `p` backwards (a loop that never ends)
        if rows < 0 or cols < 0 or namlen < 0 or namlen > len(data) - (p + 20) or (
                rows > 0 and cols > (len(data) // rows) + 1):
            raise Error("ValueError: the .mat file holds a malformed MATLAB v4 variable header")
        var var_name = mi_ascii(data, p + 20, namlen)
        var size = 8 if precision == 0 else (4 if precision <= 2 else (2 if precision <= 4 else 1))
        var at = p + 20 + namlen
        var count = rows * cols
        if var_name == name:
            var out = _MatVar()
            out.dims = [rows, cols]
            for k in range(count):  # small-loop(a 4 x 4 matrix's values)
                var q = at + k * size
                if q + size > len(data):
                    break
                if precision == 0:
                    out.values.append(mi_f64(data, q, big))
                elif precision == 1:
                    out.values.append(mi_f32(data, q, big))
                elif precision == 2:
                    out.values.append(Float64(mi_i32(data, q, big)))
                elif precision == 3:
                    out.values.append(Float64(mi_i16(data, q, big)))
                elif precision == 4:
                    out.values.append(Float64(mi_u16(data, q, big)))
                else:
                    out.values.append(Float64(Int(data[q])))
            out.found = True
            return out^
        p = at + count * size * (2 if imagf != 0 else 1)
    return _MatVar()


def _mat73_find(data: List[UInt8], name: String, path: String) raises -> _MatVar:
    """MATLAB v7.3: an HDF5 file behind a block of 512 bytes, a matrix a dataset at the root under its name, its values in
    MATLAB's order (column-major), so its HDF5 dimensions are MATLAB's in reverse. The attribute `MATLAB_class` names what
    MATLAB holds there, `MATLAB_empty` an array without a value, whose dataset is its dimensions. A cell array, a structure
    or a sparse matrix is no dataset of numbers and is refused. Once per file (SPM's few hundred bytes)."""
    var out = _MatVar()
    var f = h5_from_bytes(path, data.copy())
    var addr = h5_path(f, name)
    if addr == H5_UNDEF:
        return out^
    var o = h5_object(f, addr)
    var attrs = h5_attributes(f, o)
    var held = String("double")
    var k = h5_find_attr(attrs, "MATLAB_class")
    if k >= 0:
        var d = h5_attr_data(f, attrs[k])
        if h5_is_text(f, attrs[k].type_index):
            var words = h5_texts(f, d, attrs[k].type_index)
            if len(words) > 0:
                held = words[0].copy()
    if not o.is_dataset() or held == "char" or held == "cell" or held == "function_handle":
        raise Error("ValueError: " + schema_repr_text(path) + ": the MATLAB variable \"" + name + "\" is a "
            + ("sparse matrix or a structure" if not o.is_dataset() else held) + ", not a matrix of numbers")
    out.found = True
    if h5_find_attr(attrs, "MATLAB_empty") >= 0:
        return out^
    for i in range(len(o.space.dims) - 1, -1, -1):  # small-loop(the matrix's axes)
        out.dims.append(o.space.dims[i])
    if len(out.dims) >= 2 and out.dims[0] == 4 and out.dims[1] == 4:  # (the caller refuses any other without its values)
        var d = h5_read_data(f, o, name)
        if not memory_room(checked_mul(d.count, 8, "a MATLAB matrix's bytes")):
            raise Error("MemoryError: " + schema_repr_text(path) + ": unable to allocate the " + String(d.count) + " values of \""
                + name + "\"")
        out.values = h5_f64_values(f, d, o.type_index)
    return out^


def _mat_find(data: List[UInt8], name: String, path: String) raises -> _MatVar:
    """scipy.io.loadmat's version rule: a zero byte in the first four -> v4; else bytes 124..127 the version (1: v5,
    2: v7.3 HDF5) and the endian mark."""
    if len(data) < 4:
        return _MatVar()
    if data[0] == 0 or data[1] == 0 or data[2] == 0 or data[3] == 0:
        return _mat4_find(data, name)
    if len(data) < 128:
        raise Error("ValueError: " + schema_repr_text(path) + " is not a MATLAB file scipy.io.loadmat reads")
    var little = Int(data[126]) == 73  # "IM": written little-endian
    var big = not little
    var major = Int(data[125]) if little else Int(data[124])
    if major == 2:
        return _mat73_find(data, name, path)
    return _mat5_find(data, 128, len(data), big, name, False)


def _times_111(a: List[Float64], sign: Float64) -> List[Float64]:
    """a . T, T the identity with T[:3, 3] = sign (to_111: +1; from_111: -1)."""
    var out = a.copy()
    for i in range(4):  # small-loop(the rows)
        # sign is +1 or -1 (the two callers): an add or a subtract of the row sum, the same words as `+ sign * s`
        # (the product is exact) with no product for a compiler to fuse (contraction census 1/0, lane w95-census-d)
        var s = a[4 * i] + a[4 * i + 1] + a[4 * i + 2]
        out[4 * i + 3] = a[4 * i + 3] + s if sign > 0.0 else a[4 * i + 3] - s
    return out^


def analyze_mat_affine(mat_path: String) raises -> List[Float64]:
    """The affine of SPM's `.mat` file (module note); empty when there is no file or it is empty."""
    if not isfile(mat_path):
        return List[Float64]()
    var data = mi_file_unzipped(mat_path)
    if len(data) == 0:
        return List[Float64]()
    var a = List[Float64](length=16, fill=0.0)
    var found = _mat_find(data, "mat", mat_path)
    var flip = False
    if not found.found:
        found = _mat_find(data, "M", mat_path)
        flip = True
        if not found.found:
            raise Error("ValueError: mat file found but no \"mat\" or \"M\" in it")
    if len(found.dims) < 2 or found.dims[0] != 4 or found.dims[1] != 4 or len(found.values) < 16:
        raise Error("ValueError: " + schema_repr_text(mat_path) + " holds a \"mat\" / \"M\" that is not 4 x 4")
    for i in range(4):  # small-loop(column-major 4 x 4)
        for j in range(4):  # small-loop(column-major 4 x 4)
            a[4 * i + j] = found.values[i + 4 * j]
    if flip:
        for j in range(4):  # small-loop(diag(-1, 1, 1, 1) . M: the first row negated)
            a[j] = -a[j]
    return _times_111(a, 1.0)


def analyze_parse(path: String, var h: List[UInt8], header_path: String, image_path: String) raises -> NiftiFile:
    """A pair's 348-byte Analyze header `h` (module note, READ) as the one voxel source."""
    var f = NiftiFile()
    f.pair = True
    if len(h) < 348:  # every word below is read unchecked from the 348 header bytes
        raise mi_unknown(path)
    var le = mi_i32(h, 0, False)
    var be = mi_i32(h, 0, True)
    if le == 348:
        f.big = False
    elif be == 348:
        f.big = True
    else:
        raise mi_unknown(path)
    var big = f.big
    var spm99 = analyze_is_spm99(h)
    var ndim = mi_i16(h, 40, big)
    if ndim < 1 or ndim > 7:
        raise Error("ValueError: nibabel.spatialimages.HeaderDataError: dim[0] (" + String(ndim) + ") must be 1 .. 7")
    for k in range(ndim):  # small-loop(the file's axes)
        var d = mi_i16(h, 42 + 2 * k, big)
        if d < 0:
            raise Error("ValueError: nibabel.spatialimages.HeaderDataError: negative dimension " + String(d))
        f.dims.append(d)
    f.datatype = mi_i16(h, 70, big)
    if not analyze_type_ok(f.datatype):
        raise Error("TypeError: the Analyze image's data type " + nii_type_name(f.datatype) + " is not read as voxel "
            + "values (Mojolearn reads uint8, int16, int32, float32 and float64 Analyze volumes)")
    for k in range(8):  # small-loop(pixdim)
        f.pixdim[k] = mi_f32(h, 76 + 4 * k, big)
    f.offset = mi_offset_of(mi_f32(h, 108, big))
    # Spm2AnalyzeHeader.get_slope_inter (SPM99: the slope alone)
    var slope = mi_f32(h, 112, big)
    var inter = mi_f32(h, 116, big)
    if isfinite(slope) and slope != 0.0:
        if spm99 or not isfinite(inter):
            inter = 0.0
        f.slope = slope
        f.inter = inter
        f.scaled = Float32(slope) != Float32(1.0) or Float32(inter) != Float32(0.0)
    elif not spm99:
        var unscaled = Float64(mi_i32(h, 140, big) - mi_i32(h, 144, big))
        var scaled_range = Float64(Float32(mi_f32(h, 124, big)) - Float32(mi_f32(h, 128, big)))
        if unscaled != 0.0 and scaled_range != 0.0:
            f.slope = scaled_range / unscaled
            f.inter = mi_f32(h, 128, big) - pinned_mul_f64(f.slope, Float64(mi_i32(h, 144, big)))
            f.wide = True
            f.scaled = f.slope != 1.0 or f.inter != 0.0
    f.affine = analyze_origin_affine(h, big, f.dims)
    var spm = analyze_mat_affine(analyze_mat_path(header_path))
    if len(spm) == 16:
        f.affine = spm^
    f.header_len = 348
    var head = List[UInt8](capacity=348)
    for k in range(348):  # small-loop(the header's bytes)
        head.append(h[k])
    f.head = head^
    if not isfile(image_path):
        raise Error("FileNotFoundError: No such file or no access: '" + image_path + "'")
    f.body = mi_file_unzipped(image_path)
    var need = f.voxel_count() * nii_type_bytes(f.datatype)
    if f.offset > len(f.body) or need > len(f.body) - f.offset:
        raise Error("EOFError: Expected " + String(need) + " bytes, got " + String(max(len(f.body) - f.offset, 0))
            + " bytes from object")
    return f^


def analyze_header(source: List[UInt8], affine: List[Float64], volume: List[Int], code: Int,
                   slope: Float64) raises -> List[UInt8]:
    """The 348 header bytes of an Analyze pair written from an Analyze source (module note, WRITE)."""
    if not analyze_type_ok(code):
        raise Error("ValueError: nibabel.spatialimages.HeaderDataError: data dtype \"" + nii_type_name(code)
            + "\" known but not supported")
    var h = List[UInt8](length=348, fill=UInt8(0))
    for k in range(min(len(source), 348)):  # small-loop(the source's header bytes)
        h[k] = source[k]
    var big = mi_i32(h, 0, False) != 348
    var nd = len(volume)
    mi_put_u16(h, 40, nd, big)
    for k in range(7):  # small-loop(dim[1..7])
        mi_put_u16(h, 42 + 2 * k, volume[k] if k < nd else 1, big)
    mi_put_u16(h, 70, code, big)
    mi_put_u16(h, 72, 8 * nii_type_bytes(code), big)
    mi_put_f32(h, 108, 0.0, big)
    mi_put_f32(h, 112, slope, big)
    # update_header: the affine against the header's own (origin) affine; when it differs SpatialImage._affine2header
    # sets the zooms from it (the `.mat` written beside carries the affine itself)
    var own = analyze_origin_affine(h, big, volume)
    var same = True
    for k in range(16):  # small-loop(numpy.allclose of two 4 x 4 affines)
        if not (abs(affine[k] - own[k]) <= 1e-8 + pinned_mul_f64(1e-5, abs(own[k]))):
            same = False
    if not same:
        var vox = mi_zooms(affine)
        for k in range(min(nd, 3)):  # small-loop(pixdim[1..3])
            mi_put_f32(h, 80 + 4 * k, vox[k], big)
    return h^


def analyze_mat_bytes(affine: List[Float64]) -> List[UInt8]:
    """Spm99AnalyzeImage.to_file_map's `.mat` (module note): scipy.io.savemat({'M': M, 'mat': mat}, format='4'),
    little-endian float64 full matrices."""
    var mat = _times_111(affine, -1.0)
    var m = mat.copy()
    for j in range(4):  # small-loop(diag(-1, 1, 1, 1) . affine . from_111: the first row negated)
        m[j] = -m[j]
    var out = List[UInt8]()
    var names: List[String] = [String("M"), String("mat")]
    for v in range(2):  # small-loop(the two variables)
        mi_append_u32(out, 0)
        mi_append_u32(out, 4)
        mi_append_u32(out, 4)
        mi_append_u32(out, 0)
        mi_append_u32(out, names[v].byte_length() + 1)
        out.extend(mi_text_bytes(names[v]))
        out.append(UInt8(0))
        var values = m.copy() if v == 0 else mat.copy()
        for j in range(4):  # small-loop(column-major)
            for i in range(4):  # small-loop(column-major)
                var u = bitcast[DType.uint64](values[4 * i + j])
                for k in range(8):  # small-loop(one float64's bytes)
                    out.append(UInt8((u >> UInt64(8 * k)) & 255))
    return out^
