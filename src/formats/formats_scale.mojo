# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LABELS INTO STORED VOXELS, AS NIBABEL WRITES THEM (lane formats2, 2026-12-07; brief item 3): what
bindings/mojolearn/adapters/medimage.py `write_nifti` got from nibabel when it saved `like._image_class(volume,
like.affine, like.header)` with `header.set_data_dtype(dtype)`: the labels converted into the stored type by the
header's array writer, Python-free. ONE BODY for every writer (NIfTI-1 / NIfTI-2 single or pair, Analyze, MGH).

THE RULE (nibabel/arraywriters.py, volumeutils.array_to_file):
  the writer: a NIfTI header has a slope and an intercept (SlopeInterArrayWriter), an SPM Analyze header a slope only
    ("reading - but not writing - intercept": SlopeArrayWriter), an MGH file none (array_to_file with no writer).
    Its scaling_needed: none when numpy casts the labels' dtype to the stored one safely, when the stored type is a
    float, when the labels are empty, all zero, or hold no finite value; always for float labels into an integer type;
    for integer labels when their range leaves the stored type's.
  the scale (_do_scaling): float labels: _range_scale over the finite range (widened to 0 when a NaN is there);
    integer labels in range: none; else _iu2iu: SlopeInter first tries an intercept alone (a uint store: the minimum
    floored to float32 is the intercept; an int store: the midpoint), then a sign flip (slope -1: a uint store, labels
    all <= 0), then _range_scale. SlopeInter's _range_scale: one value -> slope 1, intercept that value; else slope =
    (in range) / (out range), the out range the stored type's range exactly representable in float32 (shared_range),
    intercept = in_min - out_min * slope (a uint store whose |in_max| < |in_min| flips the sign); a NaN fill that the
    stored type cannot hold moves the intercept. Slope's _range_scale: a uint store refuses labels of both signs
    ("Cannot scale negative and positive numbers to uint without intercept"), else in_max (or in_min) / out_max; an
    int store max(in_max / out_max, in_min / out_min). Slope and intercept are float32 (the writer's scaler_dtype),
    written into the header (1 and 0 when there is no scale).
  the voxels (array_to_file): a safe cast, a float store, or integer labels unscaled and in range: cast; integer
    labels unscaled out of range (an MGH file): clipped to the stored range; else in float64: clipped to the labels'
    finite range (float labels under a writer), minus the intercept, divided by the slope, rounded half to even
    (numpy.rint), clipped to the stored range exactly representable in float64, a NaN stored as the integer that
    reads back nearest 0.
  Python's best_float is float64 here (the arm64 laptop's longdouble; an x86 host's 80-bit longdouble differs only in
  the last bits of a slope over ranges past 2**53).

CARE: once per call: one parallel pass over the labels for their range (only when the rule needs it), one parallel pass
writing the voxels straight into the file's bytes (no intermediate copy). Every per-call decision is made once, before
the voxel loop; the loop reads the plan's words only. State: none."""
from std.math import isnan, isfinite, floor, ceil
from std.memory import bitcast
from checks.numerics import pinned_mul_f64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.tensor_view import shape_text
from formats.formats_nifti import (
    NII_UINT8, NII_INT8, NII_INT16, NII_UINT16, NII_INT32, NII_UINT32, NII_INT64, NII_UINT64, NII_FLOAT32,
    NII_FLOAT64, nii_type_bytes,
)

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]

#: the writer of a header (module note)
comptime MI_WRITER_NONE = 0
comptime MI_WRITER_SLOPE = 1
comptime MI_WRITER_SLOPE_INTER = 2

#: the labels' MEMBER dtype codes (core/fn_entry_kit.mojo)
comptime _L_F32 = 0
comptime _L_F64 = 1
comptime _L_I32 = 2
comptime _L_I64 = 3
comptime _L_U8 = 4


struct MiLayout(Copyable, Movable):
    """Where each stored voxel's label is: `volume` the stored shape (Fortran order, 2 or 3 axes), `sx`, `sy`, `sz` the
    labels' element stride along voxel axes 0, 1, 2, `count` the voxels."""
    var volume: List[Int]
    var sx: Int
    var sy: Int
    var sz: Int
    var count: Int

    def __init__(out self):
        self.volume = List[Int]()
        self.sx = 0
        self.sy = 0
        self.sz = 0
        self.count = 0


def mi_label_layout(dims: List[Int], order: List[Int], voxel_shape: List[Int]) raises -> MiLayout:
    """Python's `_labels` and write_nifti's volume: (n_slices, height, width) labels (a channel axis of 1 dropped) put
    back in the image's voxel order (labels[0] for a 2-D image, else labels.transpose(inverse of order)), checked
    against its voxel shape in Python's words."""
    var shape = dims.copy()
    if len(shape) == 4 and shape[1] == 1:
        shape = [shape[0], shape[2], shape[3]]
    if len(shape) != 3:
        raise Error("ValueError: labels must be (n_slices, height, width); got shape " + shape_text(dims))
    var lay = MiLayout()
    var into = List[Int](length=3, fill=0)  # the label array's axis of each voxel axis
    if len(order) == 0:
        lay.volume = [shape[1], shape[2]]
    else:
        lay.volume = List[Int](length=3, fill=0)
        for k in range(3):  # small-loop(the three voxel axes)
            lay.volume[order[k]] = shape[k]
            into[order[k]] = k
    var matches = len(lay.volume) <= len(voxel_shape)
    if matches:
        for k in range(len(lay.volume)):  # small-loop(the volume's axes)
            if lay.volume[k] != voxel_shape[k]:
                matches = False
    if not matches:
        raise Error("ValueError: labels of shape " + shape_text(shape) + " do not match the image's voxels "
            + shape_text(voxel_shape))
    var h = shape[1]
    var w = shape[2]
    var label_strides: List[Int] = [h * w, w, 1]
    lay.sx = w
    lay.sy = 1
    lay.sz = 0
    if len(order) != 0:
        lay.sx = label_strides[into[0]]
        lay.sy = label_strides[into[1]]
        lay.sz = label_strides[into[2]]
    lay.count = 1
    for k in range(len(lay.volume)):  # small-loop(the volume's axes)
        lay.count *= lay.volume[k]
    return lay^


@always_inline
def _label_f64(labels: Int, dtype: Int, at: Int) -> Float64:
    if dtype == _L_I32:
        return Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at])
    if dtype == _L_I64:
        return Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at])
    if dtype == _L_U8:
        return Float64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at])
    if dtype == _L_F32:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at])
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at]


@always_inline
def _label_i64(labels: Int, dtype: Int, at: Int) -> Int64:
    if dtype == _L_I32:
        return Int64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at])
    if dtype == _L_U8:
        return Int64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at])
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at]


@always_inline
def _is_float_label(dtype: Int) -> Bool:
    return dtype == _L_F32 or dtype == _L_F64


@always_inline
def _is_float_code(code: Int) -> Bool:
    return code == NII_FLOAT32 or code == NII_FLOAT64


@always_inline
def _unsigned(code: Int) -> Bool:
    return code == NII_UINT8 or code == NII_UINT16 or code == NII_UINT32 or code == NII_UINT64


def _type_lo(code: Int) -> Float64:
    """numpy's iinfo(stored).min."""
    if code == NII_INT8:
        return -128.0
    if code == NII_INT16:
        return -32768.0
    if code == NII_INT32:
        return -2147483648.0
    if code == NII_INT64:
        return -9223372036854775808.0
    return 0.0


def _type_hi(code: Int) -> Float64:
    """numpy's iinfo(stored).max, as the nearest float64 (int_to_float)."""
    if code == NII_UINT8:
        return 255.0
    if code == NII_INT8:
        return 127.0
    if code == NII_INT16:
        return 32767.0
    if code == NII_UINT16:
        return 65535.0
    if code == NII_INT32:
        return 2147483647.0
    if code == NII_UINT32:
        return 4294967295.0
    if code == NII_INT64:
        return 9223372036854775807.0
    return 18446744073709551615.0


def _shared_hi(code: Int, f32: Bool) -> Float64:
    """nibabel's shared_range(float32 | float64, stored)[1]: the stored type's largest value that the float holds
    exactly (the lower end is the type's minimum, a power of two, exact in both)."""
    if code == NII_INT32:
        return 2147483520.0 if f32 else 2147483647.0
    if code == NII_UINT32:
        return 4294967040.0 if f32 else 4294967295.0
    if code == NII_INT64:
        return 9223371487098961920.0 if f32 else 9223372036854774784.0
    if code == NII_UINT64:
        return 18446742974197923840.0 if f32 else 18446744073709549568.0
    return _type_hi(code)


def _can_cast(dtype: Int, code: Int) -> Bool:
    """numpy.can_cast(labels' dtype, stored dtype) under safe casting."""
    if code == NII_FLOAT64:
        return True
    if dtype == _L_U8:
        return code != NII_INT8
    if dtype == _L_I32:
        return code == NII_INT32 or code == NII_INT64
    if dtype == _L_I64:
        return code == NII_INT64
    if dtype == _L_F32:
        return code == NII_FLOAT32
    return False


@always_inline
def _f32(x: Float64) -> Float64:
    """The value as the writer's float32 scaler holds it (slope.setter then .item())."""
    return Float64(Float32(x))


def _floor_exact32(x: Float64) -> Float64:
    """nibabel's floor_exact(x, float32): the largest float32 not above x."""
    var f = Float32(x)
    if Float64(f) > x:
        var bits = bitcast[DType.uint32](f)
        if f > Float32(0.0):
            bits -= 1
        elif f == Float32(0.0):
            bits = UInt32(0x80000001)
        else:
            bits += 1
        f = bitcast[DType.float32](bits)
    return Float64(f)


@always_inline
def _rint(x: Float64) -> Float64:
    """numpy.rint: the nearest integer, ties to even (a value past 2**52 is already one)."""
    if not (abs(x) < 4503599627370496.0):
        return x
    var f = floor(x)
    var d = x - f
    if d > 0.5:
        return f + 1.0
    if d == 0.5 and (Int(f) % 2 != 0):
        return f + 1.0
    return f


struct MiRange(Copyable, Movable):
    """The labels' finite range (nibabel's finite_range): `lo`, `hi` (float), `ilo`, `ihi` (integer labels, exact),
    `finite` False when no value is finite (or there is none), `has_nan`."""
    var lo: Float64
    var hi: Float64
    var ilo: Int64
    var ihi: Int64
    var finite: Bool
    var has_nan: Bool

    def __init__(out self):
        self.lo = 0.0
        self.hi = 0.0
        self.ilo = 0
        self.ihi = 0
        self.finite = False
        self.has_nan = False


def mi_label_range(labels: Int, dtype: Int, n: Int) -> MiRange:
    """The labels' range: one pass split across the host's workers (each chunk's own minimum, maximum and NaN flag in
    its slot; the slots combined in chunk order: min / max do not depend on the split)."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var slots = max(tasks, 1)
    # per chunk: lo, hi (float64 words), ilo, ihi (int64 words as float64 bit patterns), finite, nan
    var words = List[Float64](length=6 * slots, fill=0.0)
    var words_at = Int(words.unsafe_ptr())
    var is_float = _is_float_label(dtype)

    def task(worker: Int) {imm chunk, imm n, imm labels, imm dtype, imm is_float, imm words_at}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        var lo = 0.0
        var hi = 0.0
        var ilo = Int64(0)
        var ihi = Int64(0)
        var seen = False
        var nan = False
        for i in range(begin, end):
            if is_float:
                var x = _label_f64(labels, dtype, i)
                if isnan(x):
                    nan = True
                    continue
                if not isfinite(x):
                    continue
                if not seen or x < lo:
                    lo = x
                if not seen or x > hi:
                    hi = x
                seen = True
            else:
                var v = _label_i64(labels, dtype, i)
                if not seen or v < ilo:
                    ilo = v
                if not seen or v > ihi:
                    ihi = v
                seen = True
        var out = _F64P(unsafe_from_address=words_at).unsafe_offset(6 * worker)
        out[unsafe_offset=0] = lo
        out[unsafe_offset=1] = hi
        out[unsafe_offset=2] = bitcast[DType.float64](ilo)
        out[unsafe_offset=3] = bitcast[DType.float64](ihi)
        out[unsafe_offset=4] = 1.0 if seen else 0.0
        out[unsafe_offset=5] = 1.0 if nan else 0.0

    host_parallelize(task, tasks)
    var r = MiRange()
    for w in range(slots):  # small-loop(the chunks, in order)
        var base = 6 * w
        if words[base + 5] != 0.0:
            r.has_nan = True
        if words[base + 4] == 0.0:
            continue
        var lo = words[base]
        var hi = words[base + 1]
        var ilo = bitcast[DType.int64](words[base + 2])
        var ihi = bitcast[DType.int64](words[base + 3])
        if not r.finite:
            r.lo = lo
            r.hi = hi
            r.ilo = ilo
            r.ihi = ihi
            r.finite = True
            continue
        r.lo = min(r.lo, lo)
        r.hi = max(r.hi, hi)
        r.ilo = min(r.ilo, ilo)
        r.ihi = max(r.ihi, ihi)
    if not is_float and r.finite:
        r.lo = Float64(r.ilo)
        r.hi = Float64(r.ihi)
    _ = words.unsafe_ptr()
    return r^


struct MiStore(Copyable, Movable):
    """How each label becomes a stored voxel (module note): `direct` a cast; `int_clip` integer labels clipped to
    [`int_lo`, `int_hi`]; else the float path with `pre` (clip to [`pre_lo`, `pre_hi`]), `inter`, `slope`, the clip
    to [`post_lo`, `post_hi`] and `nan_fill`. `slope` / `inter` are also the header's scl words (1 / 0: none)."""
    var direct: Bool
    var int_clip: Bool
    var int_lo: Int64
    var int_hi: Int64
    var pre: Bool
    var pre_lo: Float64
    var pre_hi: Float64
    var slope: Float64
    var inter: Float64
    var post_lo: Float64
    var post_hi: Float64
    var nan_fill: Float64

    def __init__(out self):
        self.direct = False
        self.int_clip = False
        self.int_lo = 0
        self.int_hi = 0
        self.pre = False
        self.pre_lo = 0.0
        self.pre_hi = 0.0
        self.slope = 1.0
        self.inter = 0.0
        self.post_lo = 0.0
        self.post_hi = 0.0
        self.nan_fill = 0.0


def _range_scale_si(mut p: MiStore, in_min: Float64, in_max: Float64, code: Int, has_nan: Bool) raises:
    """SlopeInterArrayWriter._range_scale (module note)."""
    if in_max == in_min:
        p.slope = 1.0
        p.inter = _f32(in_min)
        return
    var in_range = in_max - in_min
    var out_min = _type_lo(code)
    var out_max = _shared_hi(code, True)
    var out_range = out_max - out_min
    var slope = in_range / out_range
    var inter = 0.0
    # contraction census (lane w95-census-d, 2026-12-14): numpy rounds out_min * slope, then adds: the pinned product
    # (a bare product into the add is the compiler's to fuse; bits of the written intercept, once per write)
    if out_min == 0.0 and abs(in_max) < abs(in_min):
        inter = in_max + pinned_mul_f64(out_min, slope)
        slope = -slope
    else:
        inter = in_min - pinned_mul_f64(out_min, slope)
    p.inter = _f32(inter)
    p.slope = _f32(slope)
    if not (isfinite(p.slope) and isfinite(p.inter)):
        raise Error("ValueError: nibabel.arraywriters.ScalingError: Slope / inter not both finite")
    if not ((in_min == 0.0 or in_max == 0.0) and has_nan):
        return
    var fill_f = -p.inter / p.slope
    var fill_i = _rint(fill_f)
    if fill_i >= _type_lo(code) and fill_i <= _type_hi(code):
        return
    p.inter = _f32(-min(max(fill_f, out_min), out_max) * p.slope)


def _range_scale_s(mut p: MiStore, in_min: Float64, in_max: Float64, code: Int) raises:
    """SlopeArrayWriter._range_scale (module note)."""
    var out_min = _type_lo(code)
    var out_max = _type_hi(code)
    var slope = 0.0
    if _unsigned(code):
        if in_min < 0.0 and in_max > 0.0:
            raise Error("ValueError: nibabel.arraywriters.WriterError: Cannot scale negative and positive numbers to "
                + "uint without intercept")
        slope = in_min / out_max if in_max <= 0.0 else in_max / out_max
    else:
        slope = max(in_max / out_max, in_min / out_min)
    p.slope = _f32(slope)
    if not isfinite(p.slope) or p.slope == 0.0:
        raise Error("ValueError: nibabel.spatialimages.HeaderDataError: Slope cannot be 0 or infinite")


def _iu2iu(mut p: MiStore, r: MiRange, code: Int, writer: Int) raises:
    """(u)int labels out of the stored range (module note: SlopeInter's intercept alone, the sign flip, the range)."""
    var mn = r.lo
    var mx = r.hi
    if writer == MI_WRITER_SLOPE_INTER:
        var o_min = _type_lo(code)
        var o_max = _shared_hi(code, True)
        var mn2mx = mx - mn
        if mn2mx <= o_max - o_min:
            var inter = 0.0
            if o_min == 0.0:
                inter = _floor_exact32(mn - o_min)
            else:
                inter = _floor_exact32(mn + ceil(mn2mx / 2.0))
            if mx - inter <= o_max:
                p.inter = inter
                return
    if _unsigned(code) and mn < 0.0 and mx <= 0.0 and abs(mn) <= _type_hi(code):
        p.slope = -1.0
        return
    if writer == MI_WRITER_SLOPE_INTER:
        _range_scale_si(p, mn, mx, code, False)
    else:
        _range_scale_s(p, mn, mx, code)


def mi_store_plan(labels: Int, dtype: Int, n: Int, code: Int, writer: Int) raises -> MiStore:
    """The plan for `n` labels into stored type `code` under `writer` (module note)."""
    var p = MiStore()
    if _is_float_code(code) or _can_cast(dtype, code):
        p.direct = True
        return p^
    var r = mi_label_range(labels, dtype, n)
    var is_float = _is_float_label(dtype)
    if writer != MI_WRITER_NONE:
        # ArrayWriter.scaling_needed, then _do_scaling
        var needed = False
        if n > 0 and r.finite and not (r.lo == 0.0 and r.hi == 0.0):
            if is_float:
                needed = True
            else:
                needed = r.lo < _type_lo(code) or r.hi > _type_hi(code)
        if needed:
            if is_float:
                var mn = r.lo
                var mx = r.hi
                if r.has_nan:
                    mn = min(mn, 0.0)
                    mx = max(mx, 0.0)
                if writer == MI_WRITER_SLOPE_INTER:
                    _range_scale_si(p, mn, mx, code, r.has_nan)
                else:
                    _range_scale_s(p, mn, mx, code)
            else:
                _iu2iu(p, r, code, writer)
    var null = p.inter == 0.0 and p.slope == 1.0
    if not is_float:
        if null:
            # array_to_file: a large int to a small int, clipped to the stored range
            p.int_clip = True
            p.int_lo = Int64(Int(_type_lo(code)))
            p.int_hi = Int64(9223372036854775807)  # int64 / uint64 stores: every int64 label fits above
            if code != NII_INT64 and code != NII_UINT64:
                p.int_hi = Int64(Int(_type_hi(code)))
            return p^
    elif writer != MI_WRITER_NONE:
        # ArrayWriter._writing_range: the finite range ((0, 0) when there is none)
        p.pre = True
        p.pre_lo = r.lo if r.finite else 0.0
        p.pre_hi = r.hi if r.finite else 0.0
    p.post_lo = _type_lo(code)
    p.post_hi = _shared_hi(code, False)
    p.nan_fill = min(max(_rint(-p.inter / p.slope), p.post_lo), p.post_hi)
    return p^


@always_inline
def _put_word(dst: Int, at: Int, item: Int, big: Bool, u: UInt64):
    var out = _U8P(unsafe_from_address=dst + at * item)
    for k in range(item):  # small-loop(one voxel's bytes)
        out[unsafe_offset=item - 1 - k if big else k] = UInt8((u >> UInt64(8 * k)) & 255)


@always_inline
def _int_bits(x: Float64) -> UInt64:
    """An integral float in a stored integer range as its two's-complement word (a uint64 past 2**63 as itself)."""
    if x >= 9223372036854775808.0:
        return UInt64(x)
    return bitcast[DType.uint64](Int64(Int(x)))


def mi_store_voxels(labels: Int, dtype: Int, lay: MiLayout, dst: Int, code: Int, big: Bool, p: MiStore):
    """Every stored voxel (Fortran index t of lay.volume) from its label, at `dst` in the file's byte order, by the plan
    (module note). Split across the host's workers by voxel (each voxel written once: no task count moves a bit)."""
    var n = lay.count
    var item = nii_type_bytes(code)
    var x_dim = lay.volume[0]
    var y_dim = lay.volume[1]
    var sx = lay.sx
    var sy = lay.sy
    var sz = lay.sz
    var is_float = _is_float_label(dtype)
    var direct = p.direct
    var int_clip = p.int_clip
    var int_lo = p.int_lo
    var int_hi = p.int_hi
    var pre = p.pre
    var pre_lo = p.pre_lo
    var pre_hi = p.pre_hi
    var slope = p.slope
    var inter = p.inter
    var use_inter = inter != 0.0
    var use_slope = slope != 1.0
    var post_lo = p.post_lo
    var post_hi = p.post_hi
    var nan_fill = p.nan_fill
    if n == 0 or x_dim == 0 or y_dim == 0:
        return
    # split by voxel rows (y, z): each row's start found once, its x run read at stride sx (was a % and two // per
    # voxel); each voxel written once, no task count moves a bit
    var rows = n // x_dim
    var tasks = host_predict_task_count_work(rows, n)
    var chunk = host_predict_chunk(rows, tasks)

    def task(worker: Int) {imm chunk, imm rows, imm labels, imm dtype, imm x_dim, imm y_dim, imm sx, imm sy, imm sz,
                           imm dst, imm item, imm code, imm big, imm is_float, imm direct, imm int_clip, imm int_lo,
                           imm int_hi, imm pre, imm pre_lo, imm pre_hi, imm slope, imm inter, imm use_inter,
                           imm use_slope, imm post_lo, imm post_hi, imm nan_fill}:
        var begin = worker * chunk
        var end = min(begin + chunk, rows)
        var row = begin
        var row_at = (row % y_dim) * sy + (row // y_dim) * sz
        var x = -1
        for t in range(begin * x_dim, end * x_dim):
            # voxel (x, y[, z]) of Fortran index t, then its element of the labels (the row's start moved once per row)
            x += 1
            if x == x_dim:
                x = 0
                row += 1
                row_at = (row % y_dim) * sy + (row // y_dim) * sz
            var at = row_at + x * sx
            if code == NII_FLOAT32:
                var f = Float32(_label_f64(labels, dtype, at))
                _put_word(dst, t, 4, big, UInt64(bitcast[DType.uint32](f)))
                continue
            if code == NII_FLOAT64:
                _put_word(dst, t, 8, big, bitcast[DType.uint64](_label_f64(labels, dtype, at)))
                continue
            if not is_float and (direct or int_clip):
                var v = _label_i64(labels, dtype, at)
                if int_clip:
                    v = min(max(v, int_lo), int_hi)
                _put_word(dst, t, item, big, bitcast[DType.uint64](v))
                continue
            var w = _label_f64(labels, dtype, at)
            if pre:
                if w < pre_lo:
                    w = pre_lo
                if w > pre_hi:
                    w = pre_hi
            if use_inter:
                w = w - inter
            if use_slope:
                w = w / slope
            w = _rint(w)
            if w < post_lo:
                w = post_lo
            if w > post_hi:
                w = post_hi
            if isnan(w):
                w = nan_fill
            _put_word(dst, t, item, big, _int_bits(w))

    host_parallelize(task, tasks)
