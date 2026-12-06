# SPDX-License-Identifier: Apache-2.0
"""THE IMAGE FUNCTIONS' TYPED ENTRY (lane P3-F4 FN-SIGNAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN
the door sequences"): the work bindings/x_image_door.mojo does between its UNPACK (Python objects to words) and the
image table "mojolearn.image.v1" (image/image_plan.mojo), moved into core, Python-free: the refusals in the door's
words and order, every length, scale, order and mode word, and the ONE table operation. The generic C function call
(core/function_call.mojo) reaches it through core/function_rows_f4.mojo; the Python door keeps its own sequence until
the Python pass, which switches `_img_resize`, `_img_rescale`, `_skimage_zoom`, `_img_zoom`, `_img_map_coordinates`,
`_img_spline_filter` and `_img_resample_to_spacing` to this entry (with an allocator that makes the new Array) and
deletes them. The plan rules the door already calls are core's (image/image_plan.mojo: `img_zoom_out_dims`,
`img_zoom_ints`, `img_skimage_mode`, `img_separate_z`, ...): called here, never copied.

  IMAGE_FN_RESIZE (0)            resize: conventions 'skimage' (scipy zoom with skimage's defaults), 'pil' (Pillow's
                                 passes, with reducing_gap's reduce), 'area'
  IMAGE_FN_RESCALE (1)           rescale (skimage)
  IMAGE_FN_ZOOM (2)              scipy.ndimage.zoom
  IMAGE_FN_MAP_COORDINATES (3)   scipy.ndimage.map_coordinates
  IMAGE_FN_SPLINE_FILTER (4)     scipy.ndimage.spline_filter
  IMAGE_FN_SPLINE_FILTER1D (5)   scipy.ndimage.spline_filter1d
  IMAGE_FN_RESAMPLE (6)          nnU-Net resample_data_or_seg_to_spacing

THE REQUEST (descriptor; every word borrowed until return):
  addresses (IMAGE_FN_ADDRESSES):
    0 the image / input / data, as the caller gave it (any of float32, float64, int32, int64, uint8; its dtype in
      int 9): the door's skimage rules read the input's integer kind and item size
    1 map_coordinates' coordinates, as given (dtype in int 19)
    2 the image table of this library's column (the route row's companion: a `NativeDescriptorCall`)
    3 the output allocator (core/function_output_alloc.mojo; the one sized output "out", float32)
    4 list A (float64 words, count in int 34): resize output_shape | rescale scale | zoom zoom |
      resample_to_spacing current_spacing (a scalar arrives as one word)
    5 list B (count in int 35): resize / rescale anti_aliasing_sigma | resample_to_spacing new_spacing
    6 list C (count in int 36): resize box
    7 reserved (0)
  ints (IMAGE_FN_INTS): 0..8 the input's shape pack, 9 its dtype, 10..18 the coordinates' shape pack, 19 their
    dtype, 20 order (FN_NONE_INT: None), 21 mode (resize / rescale: 0 constant, 1 edge, 2 symmetric, 3 reflect,
    4 wrap; the scipy functions: the IMG_MODE_* word), 22 clip, 23 preserve_range, 24 anti_aliasing (-1 None,
    else its truth), 25 convention (0 skimage, 1 pil, 2 area), 26 resample (-1 None; Pillow's codes 0..5 and 6 / 7
    as given; 106 / 107 the names 'mks2013' / 'mks2021'), 27 prefilter, 28 grid_mode, 29 axis, 30 channel_axis
    (FN_NONE_INT: None), 31 is_seg, 32 order_z, 33 force_separate_z (-1 None, else its truth), 34 35 36 the lists'
    counts
  floats (IMAGE_FN_FLOATS): 0 cval, 1 reducing_gap (NaN: None), 2 separate_z_anisotropy_threshold, 3 reserved
THE RESULT: 0. The output is the sized output 0 ("out", float32, the shape the function computes).

CARE: per call, as the door: the input cast once to float32 (borrowed when it is float32), a few per-axis words, ONE
table operation (its kernels split the work over the column), one output allocation. State: none.
"""
from std.math import isnan
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import (
    FnArray, fn_array, fn_as_f32, fn_numbers, fn_table_call, fn_shape_text, fn_is_integer, fn_item_bytes,
    FN_U8, FN_NONE_INT, FnIntPtr, FnF64Ptr,
)
from core.function_output_alloc import fn_output_alloc
from image.resample_body import (
    IMG_MAX_RANK, IMG_MODE_NEAREST, IMG_FMODE_NEAREST, IMG_RULE_GRID, IMG_PIL_NEAREST, IMG_PIL_BICUBIC, IMG_PIL_MAX_TAPS,
    img_pil_support,
)
from image.image_plan import (
    IMG_OP_ZOOM, IMG_OP_MAP_COORDINATES, IMG_OP_SPLINE_FILTER, IMG_OP_PIL, IMG_OP_AREA, IMG_OP_LABELS,
    IMG_OP_PIL_REDUCED, img_pil_ksize, IMG_GAUSS_MAX_RADIUS, img_gauss_radius, img_round_half_even,
    img_identity_ok, img_zoom_out_dims, img_zoom_ints, img_zoom_floats, img_map_ints, img_spline_ints,
    img_dims_words, img_count, img_skimage_mode, img_spacing_length, img_separate_z,
)

comptime IMAGE_FN_ABI = "mojolearn.image.functions.v1"
comptime IMAGE_FN_RESIZE = 0
comptime IMAGE_FN_RESCALE = 1
comptime IMAGE_FN_ZOOM = 2
comptime IMAGE_FN_MAP_COORDINATES = 3
comptime IMAGE_FN_SPLINE_FILTER = 4
comptime IMAGE_FN_SPLINE_FILTER1D = 5
comptime IMAGE_FN_RESAMPLE = 6
comptime IMAGE_FN_OPERATION_COUNT = 7
comptime IMAGE_FN_OPERATIONS = "0 resize -;1 rescale -;2 zoom -;3 map_coordinates -;4 spline_filter -;5 spline_filter1d -;6 resample_to_spacing -"
comptime IMAGE_FN_ADDRESSES = 8
comptime IMAGE_FN_INTS = 37
comptime IMAGE_FN_FLOATS = 4

comptime _A_X = 0
comptime _A_COORDS = 1
comptime _A_TABLE = 2
comptime _A_ALLOC = 3
comptime _A_L1 = 4
comptime _A_L2 = 5
comptime _A_L3 = 6
comptime _Q_X = 0
comptime _Q_X_DTYPE = 9
comptime _Q_C = 10
comptime _Q_C_DTYPE = 19
comptime _Q_ORDER = 20
comptime _Q_MODE = 21
comptime _Q_CLIP = 22
comptime _Q_PRESERVE = 23
comptime _Q_AA = 24
comptime _Q_CONVENTION = 25
comptime _Q_RESAMPLE = 26
comptime _Q_PREFILTER = 27
comptime _Q_GRID = 28
comptime _Q_AXIS = 29
comptime _Q_CHANNEL = 30
comptime _Q_IS_SEG = 31
comptime _Q_ORDER_Z = 32
comptime _Q_FORCE_Z = 33
comptime _Q_N1 = 34
comptime _Q_N2 = 35
comptime _Q_N3 = 36
comptime _F_CVAL = 0
comptime _F_GAP = 1
comptime _F_THR = 2
#: resize / rescale's skimage mode codes (the schema's spellings), in this order
comptime _SK_REFLECT = 3
#: The kernels index with 32-bit words (bindings/x_image_door.mojo IMG_MAX_ELEMENTS).
comptime _MAX_ELEMENTS = 2147483647


def _where(name: String) -> String:
    return "mojolearn.image." + name


def _skimage_mode_name(code: Int) raises -> String:
    """The skimage mode spelling of the schema's code (0 constant, 1 edge, 2 symmetric, 3 reflect, 4 wrap)."""
    if code == 0:
        return String("constant")
    if code == 1:
        return String("edge")
    if code == 2:
        return String("symmetric")
    if code == 3:
        return String("reflect")
    if code == 4:
        return String("wrap")
    raise Error("RuntimeError: mojolearn core: image function entry: mode code " + String(code))


def _admit(x: FnArray, what: String, where: String) raises:
    """bindings/x_image_door.mojo `_img_admit`'s refusals: rank 1..IMG_MAX_RANK, at least one element, at most the
    32-bit word count (the numeric-dtype rule is the call's: every C array is numeric)."""
    var rank = x.rank()
    if rank < 1 or rank > IMG_MAX_RANK:
        raise Error("ValueError: " + where + ": " + what + " must have 1 to " + String(IMG_MAX_RANK)
                    + " dimensions, got " + String(rank))
    var n = x.count()
    if n == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty, shape " + fn_shape_text(x.dims))
    if n > _MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": " + what + " has " + String(n) + " elements; at most "
                    + String(_MAX_ELEMENTS) + " are supported")


def _out(allocator: Int, shape: List[Int], where: String) raises -> Int:
    """`_img_out`: the output's element bound, then the float32 output (sized output 0)."""
    var n = img_count(shape, len(shape))
    if n > _MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": the output would have " + String(n) + " elements; at most "
                    + String(_MAX_ELEMENTS) + " are supported")
    return fn_output_alloc(allocator, 0, shape)


def _scipy_order(order: Int, lo: Int, where: String) raises -> Int:
    if order < lo or order > 5:
        raise Error("RuntimeError: " + where + ": spline order not supported (" + String(lo) + "..5), got "
                    + String(order))
    return order


def _reals(values: List[Float64], n: Int, what: String, where: String) raises -> List[Float64]:
    """`_img_reals`: one value broadcast to `n` axes, or one value per axis (scipy `_normalize_sequence`). A C
    scalar arrives as a one-word list (the schema's scalar_as_list), so a one-word list broadcasts."""
    var out = List[Float64]()
    if len(values) == 1:
        for _ in range(n):  # small-loop(rank <= IMG_MAX_RANK)
            out.append(values[0])
        return out^
    if len(values) != n:
        raise Error("RuntimeError: " + where + ": " + what + " must have length equal to the input rank " + String(n)
                    + ", got " + String(len(values)))
    for i in range(n):  # small-loop(rank <= IMG_MAX_RANK)
        out.append(values[i])
    return out^


def _channel_axis(q: FnIntPtr, rank: Int, what: String, where: String) raises -> Int:
    """channel_axis (None -1), normalised, refused out of bounds in the door's words."""
    if q[_Q_CHANNEL] == FN_NONE_INT:
        return -1
    var ch = q[_Q_CHANNEL]
    if ch < -rank or ch >= rank:
        raise Error("ValueError: " + where + ": channel_axis " + String(ch) + " is out of bounds for " + what + " of "
                    + String(rank) + " dimensions")
    return ch + rank if ch < 0 else ch


def _run(a: FnIntPtr, op: Int, var addresses: List[Int], ints: List[Int], floats: List[Float64]) raises:
    _ = fn_table_call(a[_A_TABLE], op, addresses, ints, floats)


# ---------------------------------------------------------------------------------------------------- skimage


def _skimage_zoom(in_d: List[Int], out_d: List[Int], dtype: Int, x_address: Int, a: FnIntPtr, q: FnIntPtr,
                  f: FnF64Ptr, where: String) raises:
    """`_skimage_zoom`: skimage resize after the output shape is known (resize and rescale)."""
    var rank = len(in_d)
    var is_int = fn_is_integer(dtype)
    var item = fn_item_bytes(dtype)
    # _validate_interpolation_order (a C array is never bool: its order None is 1)
    var order = 1
    if q[_Q_ORDER] != FN_NONE_INT:
        order = q[_Q_ORDER]
        if order < 0 or order > 5:
            raise Error("ValueError: " + where + ": Spline interpolation order has to be in the range 0-5.")
    var mode_name = _skimage_mode_name(q[_Q_MODE])
    var fmode = 0
    var mode = img_skimage_mode(mode_name, where, fmode)
    var cval = f[_F_CVAL]
    var clip = q[_Q_CLIP] != 0
    var preserve_range = q[_Q_PRESERVE] != 0
    var down = False
    for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if out_d[k] < in_d[k]:
            down = True
    var aa: Bool
    if q[_Q_AA] == -1:
        aa = not (is_int and order == 0) and down
    else:
        aa = q[_Q_AA] != 0
    var sigma = List[Float64](length=IMG_MAX_RANK, fill=Float64(0))
    if aa:
        if a[_A_L2] == 0:
            for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
                var factor = Float64(in_d[k]) / Float64(out_d[k])
                var s = (factor - Float64(1)) / Float64(2)
                sigma[k] = s if s > Float64(0) else Float64(0)
        else:
            var given = fn_numbers(a[_A_L2], q[_Q_N2])
            if len(given) != 1 and len(given) != rank:
                raise Error("ValueError: " + where + ": anti_aliasing_sigma must be a scalar or have one value per"
                            + " axis (" + String(rank) + "), got " + String(len(given)))
            for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
                var s = given[0] if len(given) == 1 else given[k]
                if s < Float64(0):
                    raise Error("ValueError: " + where + ": Anti-aliasing standard deviation must be greater than or"
                                + " equal to zero")
                sigma[k] = s
        for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            if sigma[k] > Float64(1e-15) and img_gauss_radius(sigma[k]) > IMG_GAUSS_MAX_RADIUS:
                raise Error("ValueError: " + where + ": anti_aliasing_sigma " + String(sigma[k]) + " is too large")
    # convert_to_float: integers to [0, 1] (unsigned) or [-1, 1] (signed) when order > 0 and the range is not kept
    var in_scale = Float64(1)
    var in_offset = Float64(0)
    if order > 0 and not preserve_range and is_int:
        var span = Float64(1)
        for _ in range(8 * item):  # small-loop(the item's bits, at most 64)
            span = span * Float64(2)
        span = span - Float64(1)
        if dtype == FN_U8:
            in_scale = Float64(1) / span
        else:
            in_scale = Float64(2) / span
            in_offset = Float64(1) / span
    var ints = List[Int]()
    ints.append(rank)
    ints.append(mode)
    ints.append(IMG_RULE_GRID)
    ints.append(1)  # skimage's zoom prefilters
    ints.append(1 if clip else 0)
    ints.append(1 if mode_name == "constant" else 0)
    ints.append(fmode)
    ints.append(1)  # one stage
    ints.append(mode)
    ints.append(0)  # one clip range: the whole image's
    img_dims_words(ints, in_d)
    img_dims_words(ints, out_d)  # the intermediate lengths (unused with one stage)
    img_dims_words(ints, out_d)
    for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): stage 1 orders, identity where unchanged
        if k >= rank:
            ints.append(-1)
        elif in_d[k] == out_d[k] and img_identity_ok(order, True, mode):
            ints.append(-1)
        else:
            ints.append(order)
    for _ in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): no stage 2
        ints.append(-1)
    var floats = List[Float64]()
    floats.append(cval)
    floats.append(in_scale)
    floats.append(in_offset)
    for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        floats.append(sigma[k] if aa else Float64(0))
    var y = _out(a[_A_ALLOC], out_d, where)
    _run(a, IMG_OP_ZOOM, [x_address, y], ints, floats)


def _output_shape(values: List[Float64], rank: Int, mut in_d: List[Int], mut k_out: Int,
                  where: String) raises -> List[Int]:
    """`_img_output_shape` (skimage `_preprocess_resize_output_shape`)."""
    var k = len(values)
    k_out = k
    var out = List[Int]()
    for i in range(k):  # small-loop(the output's axes)
        var n = Int(values[i])
        if n < 1:
            raise Error("ValueError: " + where + ": output_shape lengths must be positive, got " + String(n))
        out.append(n)
    if k > IMG_MAX_RANK:
        raise Error("ValueError: " + where + ": output_shape may have at most " + String(IMG_MAX_RANK) + " axes")
    if k > rank:
        for _ in range(k - rank):  # small-loop(at most IMG_MAX_RANK axes)
            in_d.append(1)
    elif k == rank - 1:
        out.append(in_d[rank - 1])
    elif k < rank:
        raise Error("ValueError: " + where + ": output_shape length cannot be smaller than the image number of"
                    + " dimensions")
    return out^


def _resize(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_resize`."""
    var where = _where("resize")
    var convention = q[_Q_CONVENTION]
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "image", where)
    var in_d = x.dims.copy()
    var spatial = 0
    var out_d = _output_shape(fn_numbers(a[_A_L1], q[_Q_N1]), len(in_d), in_d, spatial, where)
    var rank = len(out_d)
    var xf = fn_as_f32(x)
    var pil_set = q[_Q_RESAMPLE] != -1 or a[_A_L3] != 0 or not isnan(f[_F_GAP])
    if convention == 0:
        if pil_set:
            raise Error("ValueError: " + where + ": resample, box and reducing_gap apply to convention='pil' only")
        _skimage_zoom(in_d, out_d, x.dtype, xf.address, a, q, f, where)
        _ = len(xf.held)  # read through its address above
        return
    # the skimage-only options must keep their defaults under the other conventions
    var skimage_set = (q[_Q_ORDER] != FN_NONE_INT or q[_Q_AA] != -1 or a[_A_L2] != 0 or q[_Q_MODE] != _SK_REFLECT
                       or f[_F_CVAL] != Float64(0) or q[_Q_CLIP] == 0 or q[_Q_PRESERVE] != 0)
    if skimage_set:
        raise Error("ValueError: " + where + ": order, mode, cval, clip, preserve_range, anti_aliasing and"
                    + " anti_aliasing_sigma apply to convention='skimage' only")
    if convention == 2:
        if pil_set:
            raise Error("ValueError: " + where + ": resample, box and reducing_gap apply to convention='pil' only")
        var ints = List[Int]()
        ints.append(rank)
        img_dims_words(ints, in_d)
        img_dims_words(ints, out_d)
        var y = _out(a[_A_ALLOC], out_d, where)
        _run(a, IMG_OP_AREA, [xf.address, y], ints, List[Float64]())
        _ = len(xf.held)
        return
    # Pillow (PIL/Image.py:2401: the reducing_gap check comes before the box)
    var gap = f[_F_GAP]
    var has_gap = not isnan(gap)
    if has_gap and not (gap >= Float64(1)):
        raise Error("ValueError: " + where + ": reducing_gap must be 1.0 or greater")
    var filt = _pil_filter(q[_Q_RESAMPLE], where)
    var box0 = List[Float64](length=IMG_MAX_RANK, fill=Float64(0))
    var box1 = List[Float64](length=IMG_MAX_RANK, fill=Float64(0))
    for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        box1[k] = Float64(in_d[k])
    if a[_A_L3] != 0:
        var items = fn_numbers(a[_A_L3], q[_Q_N3])
        if spatial == 2 and len(items) == 4:
            # Pillow's (left, upper, right, lower): axis 1 is x, axis 0 is y
            box0[1] = items[0]
            box0[0] = items[1]
            box1[1] = items[2]
            box1[0] = items[3]
        elif len(items) == 2 * spatial:
            for k in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
                box0[k] = items[2 * k]
                box1[k] = items[2 * k + 1]
        else:
            raise Error("ValueError: " + where + ": box must be (left, upper, right, lower) for a 2-D image or one"
                        + " (start, stop) pair per resized axis, flattened")
        for k in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
            if box0[k] < Float64(0) or box1[k] > Float64(in_d[k]):
                raise Error("ValueError: " + where + ": box can't exceed original image size")
            if box1[k] <= box0[k]:
                raise Error("ValueError: " + where + ": box can't be empty")
    # reducing_gap (PIL/Image.py:2422-2438): the door's reduce rule, unchanged
    var reduce = False
    var fac = List[Int](length=IMG_MAX_RANK, fill=1)
    var rb0 = List[Int](length=IMG_MAX_RANK, fill=0)
    var rb1 = List[Int](length=IMG_MAX_RANK, fill=1)
    var red_d = in_d.copy()
    if has_gap and filt != IMG_PIL_NEAREST:
        for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            rb1[k] = in_d[k]
            if k < spatial:
                var r = Int((box1[k] - box0[k]) / Float64(out_d[k]) / gap)
                fac[k] = r if r > 0 else 1
                if fac[k] > 1:
                    reduce = True
    if reduce:
        var fs = Float64(img_pil_support(filt)) - Float64(0.5)
        for k in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
            var sup = fs * ((box1[k] - box0[k]) / Float64(out_d[k]))
            var lo = Int(box0[k] - sup)  # Python int(): toward zero
            rb0[k] = lo if lo > 0 else 0
            var hv = box1[k] + sup
            var hi = Int(hv)
            if Float64(hi) < hv:
                hi += 1  # math.ceil
            rb1[k] = hi if hi < in_d[k] else in_d[k]
            red_d[k] = (rb1[k] - rb0[k] + fac[k] - 1) // fac[k]
            box0[k] = (box0[k] - Float64(rb0[k])) / Float64(fac[k])
            box1[k] = (box1[k] - Float64(rb0[k])) / Float64(fac[k])
    var ints = List[Int]()
    ints.append(rank)
    ints.append(filt)
    img_dims_words(ints, in_d)
    img_dims_words(ints, out_d)
    for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        var need = k < rank and (out_d[k] != red_d[k] or box0[k] != Float64(0) or box1[k] != Float64(red_d[k]))
        ints.append(1 if need else 0)
        if need and filt != IMG_PIL_NEAREST:
            var ks = img_pil_ksize(red_d[k], out_d[k], Float32(box0[k]), Float32(box1[k]), img_pil_support(filt))
            if ks > IMG_PIL_MAX_TAPS:
                raise Error("ValueError: " + where + ": a downscale by " + String(Float64(red_d[k]) / Float64(out_d[k]))
                            + " on axis " + String(k) + " needs more than " + String(IMG_PIL_MAX_TAPS) + " taps")
    if reduce:
        img_dims_words(ints, red_d)
        for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(fac[k])
        for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(rb0[k])
        for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(rb1[k] if k < rank else 1)
    var floats = List[Float64]()
    for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        floats.append(box0[k])
    for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        floats.append(box1[k])
    var y = _out(a[_A_ALLOC], out_d, where)
    _run(a, IMG_OP_PIL_REDUCED if reduce else IMG_OP_PIL, [xf.address, y], ints, floats)
    _ = len(xf.held)


def _pil_filter(code: Int, where: String) raises -> Int:
    """`_pil_filter` over the schema's packed code: -1 None (bicubic), Pillow's int codes as given, the names'
    codes (106 / 107: the names 'mks2013' / 'mks2021', refused in the door's str words)."""
    if code == -1:
        return IMG_PIL_BICUBIC  # Pillow's default
    if code == 106 or code == 107:
        raise Error("ValueError: " + where + ": Pillow's MKS2013 and MKS2021 filters (PIL/Image.py:153-164) are"
                    + " not supported; use 'lanczos' or 'bicubic'")
    if code == 6 or code == 7:
        raise Error("ValueError: " + where + ": Pillow's MKS2013 and MKS2021 filters (codes 6 and 7) are not"
                    + " supported; use 'lanczos' or 'bicubic'")
    if code < 0 or code > 5:
        raise Error("ValueError: " + where + ": Unknown resampling filter (" + String(code) + ")")
    return code


def _rescale(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_rescale`."""
    var where = _where("rescale")
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "image", where)
    var in_d = x.dims.copy()
    var rank = len(in_d)
    var ch = _channel_axis(q, rank, "an image", where)
    var spatial = rank - (1 if ch >= 0 else 0)
    var items = fn_numbers(a[_A_L1], q[_Q_N1])
    var scales = List[Float64]()
    if len(items) == 1:
        for _ in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
            scales.append(items[0])
    elif len(items) == spatial:
        for i in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
            scales.append(items[i])
    else:
        raise Error("ValueError: " + where + ": Supply a single scale, or one value per spatial axis")
    var out_d = List[Int]()
    var k = 0
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if ax == ch:
            out_d.append(in_d[ax])
            continue
        var s = scales[k]
        k += 1
        if not (s > Float64(0)):
            raise Error("ValueError: " + where + ": scale must be positive, got " + String(s))
        var n = img_round_half_even(s * Float64(in_d[ax]))
        out_d.append(n if n > 1 else 1)
    var xf = fn_as_f32(x)
    _skimage_zoom(in_d, out_d, x.dtype, xf.address, a, q, f, where)
    _ = len(xf.held)


# ---------------------------------------------------------------------------------------------------- scipy


def _zoom(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_zoom`."""
    var where = _where("zoom")
    var order = _scipy_order(q[_Q_ORDER], 0, where)
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "input", where)
    var in_d = x.dims.copy()
    var rank = len(in_d)
    var zooms = _reals(fn_numbers(a[_A_L1], q[_Q_N1]), rank, "zoom", where)
    var mode = q[_Q_MODE]
    var cval = f[_F_CVAL]
    var prefilter = q[_Q_PREFILTER] != 0
    var grid = q[_Q_GRID] != 0
    var out_d = img_zoom_out_dims(in_d, zooms, where)
    var ints = img_zoom_ints(in_d, out_d, order, mode, grid, prefilter)
    var floats = img_zoom_floats(cval)
    var xf = fn_as_f32(x)
    var y = _out(a[_A_ALLOC], out_d, where)
    _run(a, IMG_OP_ZOOM, [xf.address, y], ints, floats)
    _ = len(xf.held)


def _map_coordinates(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_map_coordinates`."""
    var where = _where("map_coordinates")
    var order = _scipy_order(q[_Q_ORDER], 0, where)
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "input", where)
    var c = fn_array(a, q, _A_COORDS, _Q_C, _Q_C_DTYPE)
    _admit(c, "coordinates", where)
    var rank = x.rank()
    if c.rank() < 2:
        raise Error("RuntimeError: " + where + ": input and output rank must be > 0 (coordinates must have shape"
                    + " (input.ndim, ...))")
    if c.dims[0] != rank:
        raise Error("RuntimeError: " + where + ": invalid shape for coordinate array")
    var out_shape = List[Int]()
    for k in range(1, c.rank()):  # small-loop(the coordinates' rank)
        out_shape.append(c.dims[k])
    var npts = img_count(out_shape, len(out_shape))
    var mode = q[_Q_MODE]
    var cval = f[_F_CVAL]
    var prefilter = q[_Q_PREFILTER] != 0
    var ints = img_map_ints(x.dims, npts, order, mode, prefilter)
    var xf = fn_as_f32(x)
    var cf = fn_as_f32(c)
    var y = _out(a[_A_ALLOC], out_shape, where)
    _run(a, IMG_OP_MAP_COORDINATES, [xf.address, cf.address, y], ints, [cval])
    _ = len(cf.held)
    _ = len(xf.held)


def _spline_filter(a: FnIntPtr, q: FnIntPtr, one_axis: Bool) raises:
    """`_img_spline_filter` (spline_filter and spline_filter1d)."""
    var where = _where("spline_filter1d" if one_axis else "spline_filter")
    var order = _scipy_order(q[_Q_ORDER], 0, where)
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "input", where)
    var rank = x.rank()
    var mask = (1 << rank) - 1
    if one_axis:
        var axis = q[_Q_AXIS]
        if axis < -rank or axis >= rank:
            raise Error("ValueError: " + where + ": axis " + String(axis) + " is out of bounds for array of dimension "
                        + String(rank))
        if axis < 0:
            axis += rank
        mask = 1 << axis
    var mode = q[_Q_MODE]
    var ints = img_spline_ints(x.dims, order, mode, mask)
    var xf = fn_as_f32(x)
    var y = _out(a[_A_ALLOC], x.dims, where)
    _run(a, IMG_OP_SPLINE_FILTER, [xf.address, y], ints, List[Float64]())
    _ = len(xf.held)


# ---------------------------------------------------------------------------------------------------- nnU-Net


def _resample(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_resample_to_spacing`."""
    var where = _where("resample_to_spacing")
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "data", where)
    var in_d = x.dims.copy()
    var rank = len(in_d)
    var ch = _channel_axis(q, rank, "data", where)
    var spatial = rank - (1 if ch >= 0 else 0)
    var cur = _reals(fn_numbers(a[_A_L1], q[_Q_N1]), spatial, "current_spacing", where)
    var target = _reals(fn_numbers(a[_A_L2], q[_Q_N2]), spatial, "new_spacing", where)
    for k in range(spatial):  # small-loop(the spatial axes)
        if not (cur[k] > Float64(0)) or not (target[k] > Float64(0)):
            raise Error("ValueError: " + where + ": spacings must be positive")
    var is_seg = q[_Q_IS_SEG] != 0
    var order = q[_Q_ORDER]
    var order_z = q[_Q_ORDER_Z]
    if order < 0 or order > 5 or order_z < 0 or order_z > 5:
        raise Error("ValueError: " + where + ": order and order_z must be in 0..5, got " + String(order) + " and "
                    + String(order_z))
    var thr = f[_F_THR]
    var sp = List[Int]()
    for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if k != ch:
            sp.append(k)
    var out_d = in_d.copy()
    for k in range(spatial):  # small-loop(the spatial axes)
        out_d[sp[k]] = img_spacing_length(cur[k], target[k], in_d[sp[k]])
    var forced_given = q[_Q_FORCE_Z] != -1
    var forced = q[_Q_FORCE_Z] == 1
    var z = img_separate_z(forced_given, forced, cur, target, thr, spatial)
    var sep = z >= 0
    var xf = fn_as_f32(x)
    var y = _out(a[_A_ALLOC], out_d, where)
    var same = True
    for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if in_d[k] != out_d[k]:
            same = False
    var zaxis = sp[z] if sep else -1
    var mid_d = in_d.copy()
    for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if k != ch and k != zaxis:
            mid_d[k] = out_d[k]
    var stages = 2 if (sep and in_d[zaxis] != out_d[zaxis]) else 1
    var ord1 = List[Int](length=IMG_MAX_RANK, fill=-1)
    var ord2 = List[Int](length=IMG_MAX_RANK, fill=-1)
    var stage1_out = mid_d.copy() if stages == 2 else out_d.copy()
    for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if k == ch or same:
            continue
        if stages == 2 and k == zaxis:
            ord2[k] = order_z
        elif in_d[k] != stage1_out[k]:
            ord1[k] = order
    var ints = List[Int]()
    if is_seg:
        ints.append(rank)
        ints.append(stages)
        img_dims_words(ints, in_d)
        img_dims_words(ints, mid_d if stages == 2 else out_d)
        img_dims_words(ints, out_d)
        for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(ord1[k])
        for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(ord2[k])
        _run(a, IMG_OP_LABELS, [xf.address, y], ints, List[Float64]())
        _ = len(xf.held)
        return
    ints.append(rank)
    ints.append(IMG_MODE_NEAREST)  # skimage 'edge'
    ints.append(IMG_RULE_GRID)
    ints.append(1)
    ints.append(1)  # skimage resize's default clip
    ints.append(0)
    ints.append(IMG_FMODE_NEAREST)
    ints.append(stages)
    ints.append(IMG_MODE_NEAREST)  # map_coordinates(mode='nearest')
    var gmask = 0
    if ch >= 0:
        gmask |= 1 << ch
    if sep:
        gmask |= 1 << zaxis
    ints.append(gmask)
    img_dims_words(ints, in_d)
    img_dims_words(ints, mid_d if stages == 2 else out_d)
    img_dims_words(ints, out_d)
    for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(ord1[k])
    for k in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(ord2[k])
    var floats = List[Float64]()
    floats.append(Float64(0))
    floats.append(Float64(1))
    floats.append(Float64(0))
    for _ in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): anti_aliasing=False
        floats.append(Float64(0))
    _run(a, IMG_OP_ZOOM, [xf.address, y], ints, floats)
    _ = len(xf.held)


def image_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The image functions' typed entry (module note). One call per public call; the column's table does the work."""
    try:
        if (na != IMAGE_FN_ADDRESSES or np != IMAGE_FN_INTS or nf != IMAGE_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: image function entry: the request layout differs")
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        if operation == IMAGE_FN_RESIZE:
            _resize(a, q, f)
        elif operation == IMAGE_FN_RESCALE:
            _rescale(a, q, f)
        elif operation == IMAGE_FN_ZOOM:
            _zoom(a, q, f)
        elif operation == IMAGE_FN_MAP_COORDINATES:
            _map_coordinates(a, q, f)
        elif operation == IMAGE_FN_SPLINE_FILTER:
            _spline_filter(a, q, False)
        elif operation == IMAGE_FN_SPLINE_FILTER1D:
            _spline_filter(a, q, True)
        elif operation == IMAGE_FN_RESAMPLE:
            _resample(a, q, f)
        else:
            raise Error("RuntimeError: unknown image function " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
