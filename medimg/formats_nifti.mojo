# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NIfTI READ AND WRITE IN CORE (lane core-formats, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md row 39): what
bindings/mojolearn/adapters/medimage.py did through nibabel (`_nifti`, `_slices`, `write_nifti`), Python-free, so that
every language reads a volume the same way through the one C library.

READ (nibabel's Nifti1Image / Nifti2Image / Nifti1Pair, `get_fdata(dtype=float32)` and `dataobj`):
  the file: `.nii`, `.nii.gz` (one file, magic "n+1" / "n+2"), or a `.hdr` / `.img` pair (magic "ni1" / "ni2", each
    optionally gzipped); the byte order from sizeof_hdr (348 or 540, either order); any other file is refused in
    nibabel's words ("Cannot work out file type").
  the voxels: dim[1 .. dim[0]] in the file's (Fortran) order; datatypes uint8, int8, int16, uint16, int32, uint32,
    int64, uint64, float32, float64 (complex and RGB volumes are refused by name);
  the scaling: none when scl_slope is 0 or not finite (nibabel's get_slope_inter), else raw * slope (when slope != 1)
    then + inter (when inter != 0), in nibabel's `apply_read_scaling` precision: float32 arithmetic for uint8, int8,
    int16, uint16 and float32 data, float64 for the wider types; an image is then rounded to float32 once, a mask kept
    in that type (an unscaled integer mask as int64, its stored type named in `dtype`);
  the affine: nibabel's get_best_affine (the sform when sform_code != 0, else the qform when qform_code != 0, else the
    base affine of the shape and zooms with x flipped); the qform's quaternion completed as `fillpositive`, its qfac
    pixdim[0] read as 1 unless it is -1 (nibabel's load-time fix);
  the zooms: pixdim[1 .. min(ndim, 3)] (the header's get_zooms()[:3]); the orientation: aff2axcodes (RAS+ labels).
  the slices (Python's `_slices`): a 2-D file is one slice (order None, slice_axis None); a 3-D file (or a 4-D image,
    its fourth axis the channels) is cut along `slice_axis`, the two other axes in file order: element [k, c, a, b]
    of an image (n_slices, channels, height, width), [k, a, b] of a mask.
WRITE (`write_nifti`): the labels put back in the image's voxel order (the inverse of `order`), checked against its
  voxel shape in Python's words; the image's header (and its extension bytes) with dim, datatype and bitpix set from
  the labels and the stored dtype and the scaling cleared (scl_slope = scl_inter = NaN: nibabel's "no scaling"), the
  affine fields unchanged (they hold the image's affine); the data in the header's byte order; `.gz` gzipped.

CARE: once per file: one read, one inflate, one header parse; the voxel loop is split across the host's workers by
output rows (`host_parallelize`, row-independent: no task count moves a bit). State: none."""
from std.math import isfinite, sqrt
from std.memory import bitcast
from std.os.path import isfile
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.tensor_view import shape_text
from core.member_schema_text import schema_repr_text
from medimg.formats_io import (
    MiVolume, MI_OUT_F32, MI_OUT_F64, MI_OUT_I64, mi_file_bytes, mi_write_file, mi_is_gzip, mi_gunzip, mi_gzip,
    mi_ends_with, mi_ascii, mi_u16, mi_u32, mi_i16, mi_i32, mi_i64, mi_f32, mi_f64, mi_put_u16, mi_put_u32,
    mi_put_u64, mi_put_f32, mi_put_f64,
)
from medimg.formats_orient import mi_axcodes

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: NIfTI datatype codes (nifti1.h)
comptime NII_UINT8 = 2
comptime NII_INT16 = 4
comptime NII_INT32 = 8
comptime NII_FLOAT32 = 16
comptime NII_FLOAT64 = 64
comptime NII_INT8 = 256
comptime NII_UINT16 = 512
comptime NII_UINT32 = 768
comptime NII_INT64 = 1024
comptime NII_UINT64 = 1280


def nii_type_bytes(code: Int) -> Int:
    """The element bytes of a datatype this reader takes (0: not taken)."""
    if code == NII_UINT8 or code == NII_INT8:
        return 1
    if code == NII_INT16 or code == NII_UINT16:
        return 2
    if code == NII_INT32 or code == NII_UINT32 or code == NII_FLOAT32:
        return 4
    if code == NII_FLOAT64 or code == NII_INT64 or code == NII_UINT64:
        return 8
    return 0


def nii_type_name(code: Int) -> String:
    """numpy's name of a datatype (the dtype nibabel's dataobj gives)."""
    if code == NII_UINT8:
        return "uint8"
    if code == NII_INT8:
        return "int8"
    if code == NII_INT16:
        return "int16"
    if code == NII_UINT16:
        return "uint16"
    if code == NII_INT32:
        return "int32"
    if code == NII_UINT32:
        return "uint32"
    if code == NII_INT64:
        return "int64"
    if code == NII_UINT64:
        return "uint64"
    if code == NII_FLOAT32:
        return "float32"
    if code == NII_FLOAT64:
        return "float64"
    if code == 32:
        return "complex64"
    if code == 128:
        return "RGB"
    if code == 1536:
        return "float128"
    if code == 1792:
        return "complex128"
    if code == 2304:
        return "RGBA"
    return "code " + String(code)


@always_inline
def _narrow(code: Int) -> Bool:
    """nibabel's scaled read stays float32 for these types (numpy's promotion with a float32 slope)."""
    return code == NII_UINT8 or code == NII_INT8 or code == NII_INT16 or code == NII_UINT16 or code == NII_FLOAT32


@always_inline
def _is_float(code: Int) -> Bool:
    return code == NII_FLOAT32 or code == NII_FLOAT64


struct NiftiFile(Movable):
    """One NIfTI file read whole: `head` the header file's bytes (the whole `.nii`), `body` the `.img` file's bytes
    of a pair (`pair` True; empty for a single file, whose voxels are read in `head`), `offset` the first voxel byte
    in the file that holds the voxels."""
    var head: List[UInt8]
    var body: List[UInt8]
    var pair: Bool
    var big: Bool
    var version: Int
    var header_len: Int
    var dims: List[Int]
    var datatype: Int
    var pixdim: List[Float64]
    var offset: Int
    var slope: Float64
    var inter: Float64
    var scaled: Bool
    var qform_code: Int
    var sform_code: Int
    var quat: List[Float64]
    var qoffset: List[Float64]
    var srow: List[Float64]

    def __init__(out self):
        self.head = List[UInt8]()
        self.body = List[UInt8]()
        self.pair = False
        self.big = False
        self.version = 1
        self.header_len = 348
        self.dims = List[Int]()
        self.datatype = 0
        self.pixdim = List[Float64](length=8, fill=0.0)
        self.offset = 0
        self.slope = 1.0
        self.inter = 0.0
        self.scaled = False
        self.qform_code = 0
        self.sform_code = 0
        self.quat = List[Float64](length=3, fill=0.0)
        self.qoffset = List[Float64](length=3, fill=0.0)
        self.srow = List[Float64](length=12, fill=0.0)

    def voxel_count(self) -> Int:
        var n = 1
        for k in range(len(self.dims)):  # small-loop(the file's axes: at most 7)
            n *= self.dims[k]
        return n


def _unzipped(path: String) raises -> List[UInt8]:
    var raw = mi_file_bytes(path, "FileNotFoundError: No such file or no access: '" + path + "'")
    if mi_is_gzip(raw):
        return mi_gunzip(raw, schema_repr_text(path))
    return raw^


def _swap_ext(path: String, old: String, new: String) -> String:
    """`path` with its last `old` (a lower-case extension it ends with, any case) replaced by `new`."""
    var b = path.as_bytes()
    var keep = len(b) - old.byte_length()
    return String(path[byte=0:keep]) + new


def _unknown(path: String) -> Error:
    return Error("ValueError: Cannot work out file type of \"" + path + "\"")


def nifti_open(path: String) raises -> NiftiFile:
    """The file at `path` parsed (module note, READ); refused in nibabel's words."""
    var f = NiftiFile()
    # nibabel.load: the file's existence first, then its type
    if not isfile(path):
        raise Error("FileNotFoundError: No such file or no access: '" + path + "'")
    var header_path = path.copy()
    var image_path = String("")
    if mi_ends_with(path, ".hdr") or mi_ends_with(path, ".hdr.gz"):
        f.pair = True
        image_path = _swap_ext(path, ".hdr.gz", ".img.gz") if mi_ends_with(path, ".hdr.gz") else _swap_ext(
            path, ".hdr", ".img")
    elif mi_ends_with(path, ".img") or mi_ends_with(path, ".img.gz"):
        f.pair = True
        image_path = path.copy()
        header_path = _swap_ext(path, ".img.gz", ".hdr.gz") if mi_ends_with(path, ".img.gz") else _swap_ext(
            path, ".img", ".hdr")
    elif not (mi_ends_with(path, ".nii") or mi_ends_with(path, ".nii.gz")):
        raise _unknown(path)
    var h = _unzipped(header_path)
    if len(h) < 348:
        raise _unknown(path)
    var le = mi_i32(h, 0, False)
    var be = mi_i32(h, 0, True)
    if le == 348 or le == 540:
        f.big = False
    elif be == 348 or be == 540:
        f.big = True
    else:
        raise _unknown(path)
    var big = f.big
    var size = be if big else le
    f.version = 1 if size == 348 else 2
    f.header_len = size
    if len(h) < size:
        raise _unknown(path)
    var ndim = 0
    if f.version == 1:
        var magic = mi_ascii(h, 344, 4)
        if (f.pair and magic != "ni1") or (not f.pair and magic != "n+1"):
            raise _unknown(path)
        ndim = mi_i16(h, 40, big)
        if ndim < 1 or ndim > 7:
            raise Error("ValueError: nibabel.spatialimages.HeaderDataError: dim[0] (" + String(ndim)
                + ") must be 1 .. 7")
        for k in range(ndim):  # small-loop(the file's axes: at most 7)
            f.dims.append(mi_i16(h, 42 + 2 * k, big))
        f.datatype = mi_i16(h, 70, big)
        for k in range(8):  # small-loop(the eight pixdim words)
            f.pixdim[k] = mi_f32(h, 76 + 4 * k, big)
        f.offset = Int(mi_f32(h, 108, big))
        f.slope = mi_f32(h, 112, big)
        f.inter = mi_f32(h, 116, big)
        f.qform_code = mi_i16(h, 252, big)
        f.sform_code = mi_i16(h, 254, big)
        for k in range(3):  # small-loop(the quaternion's three words, the offsets' three)
            f.quat[k] = mi_f32(h, 256 + 4 * k, big)
            f.qoffset[k] = mi_f32(h, 268 + 4 * k, big)
        for k in range(12):  # small-loop(the sform's twelve words)
            f.srow[k] = mi_f32(h, 280 + 4 * k, big)
    else:
        var magic = mi_ascii(h, 4, 3)
        if (f.pair and magic != "ni2") or (not f.pair and magic != "n+2"):
            raise _unknown(path)
        f.datatype = mi_i16(h, 12, big)
        ndim = mi_i64(h, 16, big)
        if ndim < 1 or ndim > 7:
            raise Error("ValueError: nibabel.spatialimages.HeaderDataError: dim[0] (" + String(ndim)
                + ") must be 1 .. 7")
        for k in range(ndim):  # small-loop(the file's axes: at most 7)
            f.dims.append(mi_i64(h, 24 + 8 * k, big))
        for k in range(8):  # small-loop(the eight pixdim words)
            f.pixdim[k] = mi_f64(h, 104 + 8 * k, big)
        f.offset = mi_i64(h, 168, big)
        f.slope = mi_f64(h, 176, big)
        f.inter = mi_f64(h, 184, big)
        f.qform_code = mi_i32(h, 344, big)
        f.sform_code = mi_i32(h, 348, big)
        for k in range(3):  # small-loop(the quaternion's three words, the offsets' three)
            f.quat[k] = mi_f64(h, 352 + 8 * k, big)
            f.qoffset[k] = mi_f64(h, 376 + 8 * k, big)
        for k in range(12):  # small-loop(the sform's twelve words)
            f.srow[k] = mi_f64(h, 400 + 8 * k, big)
    for k in range(ndim):  # small-loop(the file's axes)
        if f.dims[k] < 0:
            raise Error("ValueError: nibabel.spatialimages.HeaderDataError: negative dimension " + String(f.dims[k]))
    if nii_type_bytes(f.datatype) == 0:
        raise Error("TypeError: the image's data type " + nii_type_name(f.datatype) + " is not read as voxel values"
            + " (Mojolearn reads integer and float32 / float64 volumes)")
    # nibabel's get_slope_inter: a zero or non-finite slope means no scaling
    if f.slope == 0.0 or not isfinite(f.slope):
        f.scaled = False
    else:
        if not isfinite(f.inter):
            raise Error("ValueError: nibabel.spatialimages.HeaderDataError: Valid slope but invalid intercept "
                + String(f.inter))
        f.scaled = Float32(f.slope) != Float32(1.0) or Float32(f.inter) != Float32(0.0)
    if f.pair:
        f.body = _unzipped(image_path)
        if f.offset < 0:
            f.offset = 0
    else:
        # a single file's voxels start at vox_offset, never inside the header and its extension flag
        if f.offset < size + 4:
            f.offset = size + 4
    var held = len(f.body) if f.pair else len(h)
    f.head = h^
    var need = f.voxel_count() * nii_type_bytes(f.datatype)
    if f.offset + need > held:
        raise Error("EOFError: Expected " + String(need) + " bytes, got " + String(max(held - f.offset, 0))
            + " bytes from object")
    return f^


def _quat_rotation(b: Float64, c: Float64, d: Float64) raises -> List[Float64]:
    """nibabel's quat2mat(fillpositive((b, c, d))): the 3 x 3 rotation of the qform."""
    var w2 = 1.0 - (b * b + c * c + d * d)
    var w = 0.0
    if w2 < 0.0:
        if w2 < -3.0 * 1.1920928955078125e-07:
            raise Error("ValueError: w2 should be positive, but is " + String(w2))
    else:
        w = sqrt(w2)
    var n = w * w + b * b + c * c + d * d
    var r = List[Float64](length=9, fill=0.0)
    if n < 2.220446049250313e-16:
        r[0] = 1.0
        r[4] = 1.0
        r[8] = 1.0
        return r^
    var s = 2.0 / n
    var x2 = b * s
    var y2 = c * s
    var z2 = d * s
    var wx = w * x2
    var wy = w * y2
    var wz = w * z2
    var xx = b * x2
    var xy = b * y2
    var xz = b * z2
    var yy = c * y2
    var yz = c * z2
    var zz = d * z2
    r[0] = 1.0 - (yy + zz)
    r[1] = xy - wz
    r[2] = xz + wy
    r[3] = xy + wz
    r[4] = 1.0 - (xx + zz)
    r[5] = yz - wx
    r[6] = xz - wy
    r[7] = yz + wx
    r[8] = 1.0 - (xx + yy)
    return r^


def nifti_affine(f: NiftiFile) raises -> List[Float64]:
    """nibabel's get_best_affine (module note), row-major 4 x 4."""
    var a = List[Float64](length=16, fill=0.0)
    a[15] = 1.0
    if f.sform_code != 0:
        for k in range(12):  # small-loop(the sform's twelve words)
            a[k] = f.srow[k]
        return a^
    if f.qform_code != 0:
        var vox = List[Float64](length=3, fill=0.0)
        for k in range(3):  # small-loop(the three zooms)
            vox[k] = f.pixdim[k + 1]
            if vox[k] < 0.0:
                raise Error("ValueError: nibabel.spatialimages.HeaderDataError: pixdims[1,2,3] should be positive")
        var qfac = -1.0 if f.pixdim[0] == -1.0 else 1.0
        vox[2] *= qfac
        var r = _quat_rotation(f.quat[0], f.quat[1], f.quat[2])
        for i in range(3):  # small-loop(3 x 3)
            for j in range(3):  # small-loop(3 x 3)
                a[4 * i + j] = r[3 * i + j] * vox[j]
            a[4 * i + 3] = f.qoffset[i]
        return a^
    # the base affine: shape_zoom_affine(shape, zooms, x_flip=True) over the first three axes (1 for a missing one)
    for k in range(3):  # small-loop(the three axes)
        var n = Float64(f.dims[k]) if k < len(f.dims) else 1.0
        var z = f.pixdim[k + 1] if k < len(f.dims) else 1.0
        if k == 0:
            z = -z
        a[4 * k + k] = z
        a[4 * k + 3] = -((n - 1.0) / 2.0) * z
    return a^


def nifti_volume(f: NiftiFile, axis: Int, image: Bool) raises -> MiVolume:
    """A MedicalImage's fields of `f` read along `axis` (0, 1 or 2) as an image or a mask (module note)."""
    var v = MiVolume(String("nifti"))
    var nd = len(f.dims)
    if nd == 2:
        if image:
            v.shape = [1, 1, f.dims[0], f.dims[1]]
        else:
            v.shape = [1, f.dims[0], f.dims[1]]
    elif nd == 3 or (nd == 4 and image):
        var others = List[Int]()
        for a in range(3):  # small-loop(the three voxel axes)
            if a != axis:
                others.append(a)
        v.order = [axis, others[0], others[1]]
        v.slice_axis = axis
        if image:
            var channels = f.dims[3] if nd == 4 else 1
            v.shape = [f.dims[axis], channels, f.dims[others[0]], f.dims[others[1]]]
        else:
            v.shape = [f.dims[axis], f.dims[others[0]], f.dims[others[1]]]
    else:
        raise Error("ValueError: expected a 2-D or 3-D volume" + (String(" (or 4-D with channels last)") if image
            else String("")) + "; got shape " + shape_text(f.dims))
    v.affine = nifti_affine(f)
    for k in range(min(nd, 3)):  # small-loop(the header's zooms)
        v.spacing.append(f.pixdim[k + 1])
    v.orientation = mi_axcodes(v.affine, False)
    for k in range(min(nd, 3)):  # small-loop(the voxel shape: img.shape[:3])
        v.voxel_shape.append(f.dims[k])
    # the header and extension bytes write_nifti starts from (a pair's header file: its header alone)
    var keep = f.header_len if f.pair else min(f.offset, len(f.head))
    v.header = List[UInt8](capacity=keep)
    for k in range(keep):  # small-loop(the header's bytes: 348 or 540 plus the extensions)
        v.header.append(f.head[k])
    var code = f.datatype
    if image:
        v.out_dtype = MI_OUT_F32
        v.dtype_name = String("float32")
    elif f.scaled:
        v.out_dtype = MI_OUT_F32 if _narrow(code) else MI_OUT_F64
        v.dtype_name = String("float32") if _narrow(code) else String("float64")
    elif code == NII_FLOAT32:
        v.out_dtype = MI_OUT_F32
        v.dtype_name = String("float32")
    elif code == NII_FLOAT64:
        v.out_dtype = MI_OUT_F64
        v.dtype_name = String("float64")
    else:
        v.out_dtype = MI_OUT_I64
        v.dtype_name = nii_type_name(code)
    return v^


@always_inline
def _raw_f64(p: Int, code: Int, big: Bool) -> Float64:
    """The voxel at byte address `p` as a float64 (exact for every integer below 2**53)."""
    var src = _U8P(unsafe_from_address=p)
    var n = nii_type_bytes(code)
    var u = UInt64(0)
    for k in range(n):  # small-loop(one voxel's bytes)
        u = (u << 8) | UInt64(src[k if big else n - 1 - k])
    if code == NII_UINT8 or code == NII_UINT16 or code == NII_UINT32 or code == NII_UINT64:
        return Float64(u)
    if code == NII_INT8:
        return Float64(Int(u) - 256 if u >= 128 else Int(u))
    if code == NII_INT16:
        return Float64(Int(u) - 65536 if u >= 32768 else Int(u))
    if code == NII_INT32:
        return Float64(Int(u) - 4294967296 if u >= 2147483648 else Int(u))
    if code == NII_INT64:
        return Float64(bitcast[DType.int64](u))
    if code == NII_FLOAT32:
        return Float64(bitcast[DType.float32](UInt32(u)))
    return bitcast[DType.float64](u)


@always_inline
def _raw_i64(p: Int, code: Int, big: Bool) -> Int64:
    """An integer voxel exactly (uint64 above 2**63 wraps, as numpy's int64 view would not: refused by the caller's
    type, never reached for the types it reads as int64)."""
    var src = _U8P(unsafe_from_address=p)
    var n = nii_type_bytes(code)
    var u = UInt64(0)
    for k in range(n):  # small-loop(one voxel's bytes)
        u = (u << 8) | UInt64(src[k if big else n - 1 - k])
    if code == NII_INT8:
        return Int64(Int(u) - 256 if u >= 128 else Int(u))
    if code == NII_INT16:
        return Int64(Int(u) - 65536 if u >= 32768 else Int(u))
    if code == NII_INT32:
        return Int64(Int(u) - 4294967296 if u >= 2147483648 else Int(u))
    return bitcast[DType.int64](u)


def nifti_fill(f: NiftiFile, v: MiVolume, dst: Int):
    """The voxels of `f` into `dst` (v.out_dtype words, v.shape row-major): element [k, c, a, b] (or [k, a, b]) is the
    voxel whose index along order[0] is k, along order[1] a, along order[2] b, in channel c (module note); the values
    scaled as nibabel scales them. Output rows split across the host's workers."""
    var code = f.datatype
    var big = f.big
    var item = nii_type_bytes(code)
    # a single file's voxels are read where they lie in its own bytes (no copy); a pair's in its image file's
    var base = Int(f.head.unsafe_ptr()) + f.offset
    if f.pair:
        base = Int(f.body.unsafe_ptr()) + f.offset
    var nd = len(f.dims)
    # the strides (in voxels) of the file's Fortran order
    var stride = List[Int](length=4, fill=0)
    var acc = 1
    for k in range(min(nd, 4)):  # small-loop(the file's axes)
        stride[k] = acc
        acc *= f.dims[k]
    var s_slice = 0
    var s_a = stride[0]
    var s_b = stride[1] if nd >= 2 else 0
    if len(v.order) == 3:
        s_slice = stride[v.order[0]]
        s_a = stride[v.order[1]]
        s_b = stride[v.order[2]]
    var s_chan = stride[3] if nd == 4 else 0
    var image = len(v.shape) == 4
    var slices = v.shape[0]
    var channels = v.shape[1] if image else 1
    var height = v.shape[2] if image else v.shape[1]
    var width = v.shape[3] if image else v.shape[2]
    var rows = slices * channels * height
    var scaled = f.scaled
    var narrow = _narrow(code)
    var slope = f.slope
    var inter = f.inter
    var slope32 = Float32(slope)
    var inter32 = Float32(inter)
    var use_slope = slope32 != Float32(1.0)
    var use_inter = inter32 != Float32(0.0)
    var out_dtype = v.out_dtype
    var tasks = host_predict_task_count_work(rows, rows * width)
    var chunk = host_predict_chunk(rows, tasks)

    def task(worker: Int) {imm chunk, imm rows, imm channels, imm height, imm width, imm s_slice, imm s_chan,
                           imm s_a, imm s_b, imm base, imm item, imm code, imm big, imm scaled, imm narrow, imm slope,
                           imm inter, imm slope32, imm inter32, imm use_slope, imm use_inter, imm out_dtype, imm dst}:
        var begin = worker * chunk
        var end = min(begin + chunk, rows)
        for row in range(begin, end):
            var a = row % height
            var kc = row // height
            var c = kc % channels
            var k = kc // channels
            var voxel0 = k * s_slice + c * s_chan + a * s_a
            for b in range(width):
                var p = base + (voxel0 + b * s_b) * item
                var at = row * width + b
                if out_dtype == MI_OUT_I64:
                    _I64P(unsafe_from_address=dst)[at] = _raw_i64(p, code, big)
                    continue
                var raw = _raw_f64(p, code, big)
                if not scaled:
                    if out_dtype == MI_OUT_F32:
                        _F32P(unsafe_from_address=dst)[at] = Float32(raw)
                    else:
                        _F64P(unsafe_from_address=dst)[at] = raw
                elif narrow:
                    var x = Float32(raw)
                    if use_slope:
                        x = x * slope32
                    if use_inter:
                        x = x + inter32
                    if out_dtype == MI_OUT_F32:
                        _F32P(unsafe_from_address=dst)[at] = x
                    else:
                        _F64P(unsafe_from_address=dst)[at] = Float64(x)
                else:
                    var y = raw
                    if use_slope:
                        y = y * Float64(slope32)
                    if use_inter:
                        y = y + Float64(inter32)
                    if out_dtype == MI_OUT_F32:
                        _F32P(unsafe_from_address=dst)[at] = Float32(y)
                    else:
                        _F64P(unsafe_from_address=dst)[at] = y

    host_parallelize(task, tasks)
    _ = f.body.unsafe_ptr()
    _ = f.head.unsafe_ptr()


# ---- write_nifti


def nii_dtype_code(text: String) raises -> Int:
    """numpy's dtype spelling (a name, or its type code with an optional byte-order mark) as the NIfTI datatype
    nibabel stores; refused as numpy and nibabel refuse."""
    var t = text.copy()
    if t.byte_length() > 1 and (t.startswith("<") or t.startswith(">") or t.startswith("=") or t.startswith("|")):
        t = String(t[byte=1:t.byte_length()])
    if t == "uint8" or t == "u1" or t == "B" or t == "ubyte":
        return NII_UINT8
    if t == "int8" or t == "i1" or t == "b" or t == "byte":
        return NII_INT8
    if t == "int16" or t == "i2" or t == "h" or t == "short":
        return NII_INT16
    if t == "uint16" or t == "u2" or t == "H" or t == "ushort":
        return NII_UINT16
    if t == "int32" or t == "i4" or t == "i" or t == "intc":
        return NII_INT32
    if t == "uint32" or t == "u4" or t == "I" or t == "uintc":
        return NII_UINT32
    if t == "int64" or t == "i8" or t == "l" or t == "q" or t == "int" or t == "long" or t == "longlong" or t == "int_":
        return NII_INT64
    if t == "uint64" or t == "u8" or t == "L" or t == "Q" or t == "uint" or t == "ulonglong":
        return NII_UINT64
    if t == "float32" or t == "f4" or t == "f" or t == "single":
        return NII_FLOAT32
    if t == "float64" or t == "f8" or t == "d" or t == "float" or t == "double" or t == "float_":
        return NII_FLOAT64
    if t == "bool" or t == "?" or t == "float16" or t == "f2" or t == "e" or t == "half" or t == "complex64" or (
            t == "c8") or t == "complex128" or t == "c16" or t == "complex":
        raise Error("ValueError: nibabel.spatialimages.HeaderDataError: data dtype \"" + t + "\" not supported")
    raise Error("TypeError: data type " + schema_repr_text(text) + " not understood")


@always_inline
def _range_ok(code: Int, x: Float64) -> Bool:
    if code == NII_UINT8:
        return x >= 0.0 and x <= 255.0
    if code == NII_INT8:
        return x >= -128.0 and x <= 127.0
    if code == NII_INT16:
        return x >= -32768.0 and x <= 32767.0
    if code == NII_UINT16:
        return x >= 0.0 and x <= 65535.0
    if code == NII_INT32:
        return x >= -2147483648.0 and x <= 2147483647.0
    if code == NII_UINT32:
        return x >= 0.0 and x <= 4294967295.0
    if code == NII_UINT64:
        return x >= 0.0 and x < 9223372036854775808.0
    return x >= -9223372036854775808.0 and x < 9223372036854775808.0


def nifti_write(labels: Int, label_dtype: Int, dims: List[Int], header: List[UInt8], order: List[Int],
                voxel_shape: List[Int], path: String, stored: Int) raises:
    """`write_nifti`'s file (module note, WRITE). `labels` the (n_slices, height, width) array at its address (or
    (n_slices, 1, height, width): its channel axis dropped, as Python's `_labels`), `label_dtype` its MEMBER dtype
    (I32 2, I64 3, U8 4, F32 0, F64 1); `header`, `order`, `voxel_shape` the image's RESULT fields."""
    var shape = dims.copy()
    if len(shape) == 4 and shape[1] == 1:
        shape = [shape[0], shape[2], shape[3]]
    if len(shape) != 3:
        raise Error("ValueError: labels must be (n_slices, height, width); got shape " + shape_text(dims))
    if not (mi_ends_with(path, ".nii") or mi_ends_with(path, ".nii.gz")):
        raise Error("ValueError: write_nifti writes a .nii or .nii.gz file; got " + schema_repr_text(path))
    if len(header) < 348:
        raise Error("TypeError: write_nifti: like is not an image read from a NIfTI file (it holds no header)")
    # the volume's shape: Python's labels[0] for a 2-D image, else labels.transpose(inverse of order)
    var volume = List[Int]()
    var into = List[Int](length=3, fill=0)  # the label array's axis of each voxel axis
    if len(order) == 0:
        volume = [shape[1], shape[2]]
    else:
        volume = List[Int](length=3, fill=0)
        for k in range(3):  # small-loop(the three voxel axes)
            volume[order[k]] = shape[k]
            into[order[k]] = k
    var matches = len(volume) <= len(voxel_shape)
    if matches:
        for k in range(len(volume)):  # small-loop(the volume's axes)
            if volume[k] != voxel_shape[k]:
                matches = False
    if not matches:
        raise Error("ValueError: labels of shape " + shape_text(shape) + " do not match the image's voxels "
            + shape_text(voxel_shape))
    var item = nii_type_bytes(stored)
    var le = mi_i32(header, 0, False)
    var big = not (le == 348 or le == 540)
    var size = mi_i32(header, 0, big)
    var head = header.copy()
    if size == 348:
        # a pair's header (348 bytes, no extension flag) gains the single file's four flag bytes
        if len(head) < 352:
            head.resize(352, UInt8(0))
        var nd = len(volume)
        mi_put_u16(head, 40, nd, big)
        for k in range(7):  # small-loop(dim[1..7])
            mi_put_u16(head, 42 + 2 * k, volume[k] if k < nd else 1, big)
        mi_put_u16(head, 70, stored, big)
        mi_put_u16(head, 72, 8 * item, big)
        mi_put_f32(head, 108, Float64(len(head)), big)
        mi_put_f32(head, 112, bitcast[DType.float64](UInt64(0x7FF8000000000000)), big)
        mi_put_f32(head, 116, bitcast[DType.float64](UInt64(0x7FF8000000000000)), big)
        head[344] = UInt8(110)  # "n+1\0": a single file
        head[345] = UInt8(43)
        head[346] = UInt8(49)
        head[347] = UInt8(0)
    else:
        if len(head) < 544:
            head.resize(544, UInt8(0))
        var nd = len(volume)
        mi_put_u16(head, 12, stored, big)
        mi_put_u16(head, 14, 8 * item, big)
        mi_put_u64(head, 16, UInt64(nd), big)
        for k in range(7):  # small-loop(dim[1..7])
            mi_put_u64(head, 24 + 8 * k, UInt64(volume[k] if k < nd else 1), big)
        mi_put_u64(head, 168, UInt64(len(head)), big)
        mi_put_f64(head, 176, bitcast[DType.float64](UInt64(0x7FF8000000000000)), big)
        mi_put_f64(head, 184, bitcast[DType.float64](UInt64(0x7FF8000000000000)), big)
        head[4] = UInt8(110)  # "n+2\0\r\n\032\n"
        head[5] = UInt8(43)
        head[6] = UInt8(50)
    var n = 1
    for k in range(len(volume)):  # small-loop(the volume's axes)
        n *= volume[k]
    var offset = len(head)
    var data = head^
    data.resize(offset + n * item, UInt8(0))
    # every voxel in Fortran order from the labels' C order; the values checked and stored in the header's order
    var h = shape[1]
    var w = shape[2]
    var x_dim = volume[0]
    var y_dim = volume[1]
    var flat_out = Int(data.unsafe_ptr()) + offset
    var bad = List[Int64](length=1, fill=Int64(-1))
    var bad_at = Int(bad.unsafe_ptr())
    # the labels' element stride of each voxel axis (resolved once: a 2-D image's labels[0] is (x, y) itself)
    var label_strides: List[Int] = [h * w, w, 1]
    var sx = w
    var sy = 1
    var sz = 0
    if len(order) != 0:
        sx = label_strides[into[0]]
        sy = label_strides[into[1]]
        sz = label_strides[into[2]]
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(worker: Int) {imm chunk, imm n, imm labels, imm label_dtype, imm x_dim, imm y_dim, imm sx, imm sy,
                           imm sz, imm flat_out, imm item, imm stored, imm big, imm bad_at}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        for t in range(begin, end):
            # voxel (x, y[, z]) of Fortran index t, then its element of the labels
            var x = t % x_dim
            var rest = t // x_dim
            var y = rest % y_dim
            var z = rest // y_dim
            var at = x * sx + y * sy + z * sz
            var value = 0.0
            if label_dtype == 2:
                value = Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=labels)[at])
            elif label_dtype == 3:
                value = Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels)[at])
            elif label_dtype == 4:
                value = Float64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=labels)[at])
            elif label_dtype == 0:
                value = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=labels)[at])
            else:
                value = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=labels)[at]
            var p = flat_out + t * item
            var out = _U8P(unsafe_from_address=p)
            if stored == NII_FLOAT32:
                var u = UInt64(bitcast[DType.uint32](Float32(value)))
                for k in range(4):
                    out[3 - k if big else k] = UInt8((u >> UInt64(8 * k)) & 255)
                continue
            if stored == NII_FLOAT64:
                var u = bitcast[DType.uint64](value)
                for k in range(8):
                    out[7 - k if big else k] = UInt8((u >> UInt64(8 * k)) & 255)
                continue
            if not _range_ok(stored, value) or Float64(Int(value)) != value:
                _I64P(unsafe_from_address=bad_at)[0] = Int64(at)
                continue
            var u = bitcast[DType.uint64](Int64(Int(value)))
            for k in range(item):
                out[item - 1 - k if big else k] = UInt8((u >> UInt64(8 * k)) & 255)

    host_parallelize(task, tasks)
    if bad[0] >= 0:
        raise Error("ValueError: labels hold a value at flat position " + String(bad[0]) + " that the stored dtype "
            + nii_type_name(stored) + " cannot hold exactly; give a wider integer dtype (\"int16\", \"int32\")")
    if mi_ends_with(path, ".gz"):
        mi_write_file(path, mi_gzip(data))
    else:
        mi_write_file(path, data)
    _ = data.unsafe_ptr()
