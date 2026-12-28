# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IMAGE FUNCTIONS' TYPED ENTRY (lane P3-F4 FN-SIGNAL, 2026-12-06; rewritten by audit P3-F4 onto the function
surface's settled mechanisms; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN the door sequences"): the work
bindings/x_image_door.mojo does between its UNPACK (Python objects to words) and the image table "mojolearn.image.v1"
(image/image_plan.mojo), moved into core, Python-free: the refusals in the door's words and order, every length,
scale, order and mode word, and the ONE table operation. The generic C function call (core/function_call.mojo)
reaches it through image/function_rows_image.mojo; the Python door keeps its own sequence until the Python pass, which
switches `_img_resize`, `_img_rescale`, `_skimage_zoom`, `_img_zoom`, `_img_map_coordinates`, `_img_spline_filter`
and `_img_resample_to_spacing` to this entry and deletes them. The plan rules the door already calls are core's
(image/image_plan.mojo: `img_zoom_out_dims`, `img_zoom_ints`, `img_skimage_mode`, `img_separate_z`, ...): called
here, never copied.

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
    0 the image / input / data, as the caller gave it (float32, float64, int32, int64, uint8, uint32; its dtype in
      int 9): the door's skimage rules read the input's integer kind and item size
    1 map_coordinates' coordinates, as given (dtype in int 19)
    2 the image table of this library's column (the route row's companion: a `NativeDescriptorCall`)
    3 not lent by the call and not read (the entry's fields are passed to its steps by reference; lane w912a)
    4 list L1 (float64 words, count in int 34): resize output_shape | rescale scale | zoom zoom |
      resample_to_spacing current_spacing (a list form only; a number form's value is float 5)
    5 list L2 (count in int 35): resize / rescale anti_aliasing_sigma | resample_to_spacing new_spacing (a list
      form only; a number form's value is float 6)
    6 list L3 (count in int 36): resize box
    7 resize / rescale mode, its UTF-8 text (the layout's `texts`; its byte count in int 44): read by the door's own
      `img_skimage_mode`
    8 the scipy functions' `output`, written in place (image/ndi_output.mojo; its rank, extents and dtype ints 45 .. 54)
  ints (IMAGE_FN_INTS): 0 the input's rank (rank_pack), 1..8 its extents (extents_pack), 9 its dtype (dtype_pack),
    10 / 11..18 the coordinates' rank / extents, 19 their dtype, 20 order, 21 the scipy functions' mode
    (IMG_MODE_*), 22 clip, 23 preserve_range, 24 anti_aliasing's absent-value flag (none_flag_word; its truth is
    float 3), 25 convention (0 skimage, 1 pil, 2 area), 26 resample's code (a form word: read with fn_word_int),
    27 prefilter, 28 grid_mode, 29 axis, 30 channel_axis, 31 is_seg, 32 order_z, 33 force_separate_z's
    absent-value flag (its truth is float 4), 34 35 36 the lists' counts, 37 order's absent-value flag (resize /
    rescale), 38 channel_axis's absent-value flag, 39 resample's FORM (0 None, 1 a name, 2 an int), 40
    reducing_gap's absent-value flag, 41 L1's FORM (1 a number, 2 a sequence), 42 L2's FORM (0 None, 1 a number,
    2 a sequence, 3 a str, 4 a bool: anti_aliasing_sigma is read only when anti-aliasing applies, as the door
    reads it), 43 box's FORM (0 None, 1 not a sequence, 2 a sequence), 44 mode's text length
  floats (IMAGE_FN_FLOATS): 0 cval, 1 reducing_gap, 2 separate_z_anisotropy_threshold, 3 anti_aliasing's value,
    4 force_separate_z's value, 5 L1's number, 6 L2's number
  The union FORM words (ints 39, 41, 42, 43) tell the caller's VALUE KIND (a number, a sequence, None), never its
  length: scipy's `_normalize_sequence` broadcasts a scalar and refuses a one-element sequence for a rank above 1.
THE RESULT WORD: a RESULT this entry mints (`entry_result`: core/fn_entry_kit.mojo FnResult) holding the one field
"out", float32, of the shape the function computes (the door's new float32 Array).

CARE: per call, as the door: the input cast once to float32 (borrowed when it is float32), a few per-axis words, ONE
table operation (its kernels split the work over the column), one output allocation. State: none.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_write import on_device
from core.fn_entry_kit import (
    FnArray, fn_array, fn_numbers, fn_table_call, fn_shape_text, fn_is_integer, fn_item_bytes,
    fn_cast_kind, fn_text, FnResult,
    FN_F32, FnIntPtr, FnF64Ptr,
)
from core.fn_entry_kit import FN_F64  # lane w641 (T12): ndimage's float64 answers
from core.fn_words import fn_given, fn_word_int
from core.cast_in import CAST_KIND_UNSIGNED
from image.ndi_lent import ImageArg, ImageFields, image_arg32
from image.ndi_output import ndi_land
from image.resample_body import (
    IMG_MAX_RANK, IMG_MODE_NEAREST, IMG_FMODE_NEAREST, IMG_RULE_GRID, IMG_PIL_NEAREST, IMG_PIL_BICUBIC, IMG_PIL_MAX_TAPS,
    img_pil_support,
)
from image.image_plan import (
    IMG_OP_ZOOM, IMG_OP_MAP_COORDINATES, IMG_OP_SPLINE_FILTER, IMG_OP_PIL, IMG_OP_AREA, IMG_OP_LABELS,
    IMG_OP_PIL_REDUCED, img_pil_ksize, IMG_GAUSS_MAX_RADIUS, img_gauss_radius, img_round_half_even,
    img_identity_ok, img_zoom_out_dims, img_zoom_ints, img_zoom_floats, img_map_ints, img_spline_ints,
    img_dims_words, img_count, img_skimage_mode, img_spacing_length, img_separate_z, IMG_LENT_SHIFT,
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
comptime IMAGE_FN_ADDRESSES = 9
comptime IMAGE_FN_INTS = 55
comptime _A_OUTPUT = 8
comptime _Q_OUTPUT = 45
comptime IMAGE_FN_FLOATS = 7

comptime _A_X = 0
comptime _A_COORDS = 1
comptime _A_TABLE = 2
comptime _A_L1 = 4
comptime _A_L2 = 5
comptime _A_L3 = 6
comptime _A_MODE = 7
comptime _Q_X = 0
comptime _Q_X_DTYPE = 9
comptime _Q_C = 10
comptime _Q_C_DTYPE = 19
comptime _Q_ORDER = 20
comptime _Q_MODE = 21
comptime _Q_CLIP = 22
comptime _Q_PRESERVE = 23
comptime _Q_AA_GIVEN = 24
comptime _Q_CONVENTION = 25
comptime _Q_RESAMPLE = 26
comptime _Q_PREFILTER = 27
comptime _Q_GRID = 28
comptime _Q_AXIS = 29
comptime _Q_CHANNEL = 30
comptime _Q_IS_SEG = 31
comptime _Q_ORDER_Z = 32
comptime _Q_FORCE_Z_GIVEN = 33
comptime _Q_N1 = 34
comptime _Q_N2 = 35
comptime _Q_N3 = 36
comptime _Q_ORDER_GIVEN = 37
comptime _Q_CHANNEL_GIVEN = 38
comptime _Q_RESAMPLE_FORM = 39
comptime _Q_GAP_GIVEN = 40
comptime _Q_L1_FORM = 41
comptime _Q_L2_FORM = 42
comptime _Q_BOX_FORM = 43
comptime _Q_MODE_LENGTH = 44
comptime _F_CVAL = 0
comptime _F_GAP = 1
comptime _F_THR = 2
comptime _F_AA = 3
comptime _F_FORCE_Z = 4
comptime _F_L1 = 5
comptime _F_L2 = 6
#: the union forms' words (module note)
comptime _FORM_NONE = 0
comptime _FORM_NUMBER = 1
comptime _FORM_SEQUENCE = 2
comptime _FORM_STR = 3
comptime _FORM_BOOL = 4
#: resample's forms: a name (its code in int 26: Pillow's 0..5; the row refuses 'mks2013' and 'mks2021'), an int
comptime _RESAMPLE_NAME = 1
comptime _RESAMPLE_INT = 2
#: The kernels index with 32-bit words (bindings/x_image_door.mojo IMG_MAX_ELEMENTS).
comptime _MAX_ELEMENTS = 2147483647


def _where(name: String) -> String:
    return "mojolearn.image." + name


def _ndi_where(name: String) -> String:
    """lane w641 (T12): zoom, map_coordinates, spline_filter and spline_filter1d are SciPy's, served in `ndimage`
    (core/schema/functions/ndimage.json; this entry still runs them)."""
    return "mojolearn.ndimage." + name


def _fields(there: Bool) -> ImageFields:
    """The RESULT of every image function: the one float32 field "out" (image.json's "entry" output), on the device where
    the call lent an array there (`there`)."""
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [FN_F32]
    return ImageFields(FnResult(names^, dtypes^), there)


def _admit(x: FnArray, what: String, where: String) raises:
    """bindings/x_image_door.mojo `_img_admit`'s refusals (:224-233): rank 1..IMG_MAX_RANK, at least one element, at
    most the 32-bit word count (the numeric-dtype rule is the call's: every C array is numeric)."""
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


def _out(mut fields: ImageFields, shape: List[Int], where: String) raises -> Int:
    """`_img_out` (:240-245): the output's element bound, then the float32 field "out"."""
    var n = img_count(shape, len(shape))
    if n > _MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": the output would have " + String(n) + " elements; at most "
                    + String(_MAX_ELEMENTS) + " are supported")
    return fields.alloc(0, shape)


def _scipy_order(order: Int, lo: Int, where: String) raises -> Int:
    """`_scipy_order` (:596-601)."""
    if order < lo or order > 5:
        raise Error("RuntimeError: " + where + ": spline order not supported (" + String(lo) + "..5), got "
                    + String(order))
    return order


def _reals(form: Int, scalar: Float64, values: List[Float64], n: Int, what: String,
           where: String) raises -> List[Float64]:
    """`_img_reals` (:150-164, scipy `_normalize_sequence`): a NUMBER broadcast to `n` axes, or a SEQUENCE of exactly
    `n` values (a one-element sequence for n > 1 is refused, as Python refuses it). The value kind decides (the
    union's form word), never the length (audit P3-F4: the lane broadcast any one-element list)."""
    var found = List[Float64]()
    if form == _FORM_NUMBER:
        for _ in range(n):  # small-loop(rank <= IMG_MAX_RANK)
            found.append(scalar)
        return found^
    if len(values) != n:
        raise Error("RuntimeError: " + where + ": " + what + " must have length equal to the input rank " + String(n)
                    + ", got " + String(len(values)))
    for i in range(n):  # small-loop(rank <= IMG_MAX_RANK)
        found.append(values[i])
    return found^


def _items(form: Int, scalar: Float64, address: Int, count: Int) -> List[Float64]:
    """`_img_items` (:137-147): a number is one item, a sequence its items (rescale's scale and anti_aliasing_sigma,
    whose door rules read the item count)."""
    if form == _FORM_NUMBER:
        var one: List[Float64] = [scalar]
        return one^
    return fn_numbers(address, count)


def _channel_axis(q: FnIntPtr, rank: Int, what: String, where: String) raises -> Int:
    """channel_axis (None: -1, its absent-value flag), normalised, refused out of bounds in the door's words
    (:558-564, :716-722)."""
    if not fn_given(q, _Q_CHANNEL_GIVEN):
        return -1
    var ch = q[unsafe_offset=_Q_CHANNEL]
    if ch < -rank or ch >= rank:
        raise Error("ValueError: " + where + ": channel_axis " + String(ch) + " is out of bounds for " + what + " of "
                    + String(rank) + " dimensions")
    return ch + rank if ch < 0 else ch


def _like_input(mut fields: ImageFields, x: FnArray) raises:
    """lane w641 (T12 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): ndimage's interpolation answers in the
    input's float dtype (SciPy's output=None is input.dtype): a float64 input's float32 result widened once
    (core/fn_entry_kit.mojo `FnResult.widen`; the entry keeps such an answer in host memory); any other input keeps float32
    (SciPy rounds an integer input back to its integer dtype; this library answers float32, stated in the docs). Once per
    call."""
    if x.dtype == FN_F64:
        fields.fields.widen(0)


def _run(fields: ImageFields, a: FnIntPtr, op: Int, var addresses: List[Int], ints: List[Int], floats: List[Float64],
         lent: Int) raises:
    """One operation of the column's table. `lent`: which of its input addresses are device memory (`ImageArg.bit`); the
    answer, its last address, is where the fields say."""
    var there = lent
    if fields.there():
        there |= 1 << (len(addresses) - 1)
    _ = fn_table_call(a[unsafe_offset=_A_TABLE], op | (there << IMG_LENT_SHIFT), addresses, ints, floats)


# ---------------------------------------------------------------------------------------------------- skimage


def _skimage_zoom(mut fields: ImageFields, in_d: List[Int], out_d: List[Int], dtype: Int, x: ImageArg, a: FnIntPtr,
                  q: FnIntPtr, f: FnF64Ptr, mode_name: String, where: String) raises:
    """`_skimage_zoom` (:271-376): skimage resize after the output shape is known (resize and rescale)."""
    var rank = len(in_d)
    var is_int = fn_is_integer(dtype)
    var item = fn_item_bytes(dtype)
    # _validate_interpolation_order (a C array is never bool: its order None is 1)
    var order = 1
    if fn_given(q, _Q_ORDER_GIVEN):
        order = q[unsafe_offset=_Q_ORDER]
        if order < 0 or order > 5:
            raise Error("ValueError: " + where + ": Spline interpolation order has to be in the range 0-5.")
    var fmode = 0
    var mode = img_skimage_mode(mode_name, where, fmode)
    var cval = f[unsafe_offset=_F_CVAL]
    var clip = q[unsafe_offset=_Q_CLIP] != 0
    var preserve_range = q[unsafe_offset=_Q_PRESERVE] != 0
    var down = False
    for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if out_d[k] < in_d[k]:
            down = True
    var aa: Bool
    if not fn_given(q, _Q_AA_GIVEN):
        aa = not (is_int and order == 0) and down
    else:
        aa = f[unsafe_offset=_F_AA] != Float64(0)  # Python's bool(): a NaN is True
    var sigma = List[Float64](length=IMG_MAX_RANK, fill=Float64(0))
    if aa:
        var form = q[unsafe_offset=_Q_L2_FORM]
        if form == _FORM_NONE:
            for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
                var factor = Float64(in_d[k]) / Float64(out_d[k])
                var s = (factor - Float64(1)) / Float64(2)
                sigma[k] = s if s > Float64(0) else Float64(0)
        else:
            if form == _FORM_STR or form == _FORM_BOOL:
                # the door reads anti_aliasing_sigma only here (:316-321): a str / bool is refused only now
                raise Error("TypeError: " + where + ": anti_aliasing_sigma must be a real number, got "
                            + ("str" if form == _FORM_STR else "bool"))
            var given = _items(form, f[unsafe_offset=_F_L2], a[unsafe_offset=_A_L2], q[unsafe_offset=_Q_N2])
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
        if fn_cast_kind(dtype) == CAST_KIND_UNSIGNED:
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
    var y = _out(fields, out_d, where)
    _run(fields, a, IMG_OP_ZOOM, [x.address, y], ints, floats, x.bit(0))


def _output_shape(values: List[Float64], rank: Int, mut in_d: List[Int], mut k_out: Int,
                  where: String) raises -> List[Int]:
    """`_img_output_shape` (:379-405, skimage `_preprocess_resize_output_shape`)."""
    var k = len(values)
    k_out = k
    var found = List[Int]()
    for i in range(k):  # small-loop(the output's axes)
        var n = Int(values[i])
        if n < 1:
            raise Error("ValueError: " + where + ": output_shape lengths must be positive, got " + String(n))
        found.append(n)
    if k > IMG_MAX_RANK:
        raise Error("ValueError: " + where + ": output_shape may have at most " + String(IMG_MAX_RANK) + " axes")
    if k > rank:
        for _ in range(k - rank):  # small-loop(at most IMG_MAX_RANK axes)
            in_d.append(1)
    elif k == rank - 1:
        found.append(in_d[rank - 1])
    elif k < rank:
        raise Error("ValueError: " + where + ": output_shape length cannot be smaller than the image number of"
                    + " dimensions")
    return found^


def _resize(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_resize` (:408-545)."""
    var where = _where("resize")
    var convention = q[unsafe_offset=_Q_CONVENTION]
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "image", where)
    var in_d = x.dims.copy()
    var spatial = 0
    var out_d = _output_shape(fn_numbers(a[unsafe_offset=_A_L1], q[unsafe_offset=_Q_N1]), len(in_d), in_d, spatial, where)
    var rank = len(out_d)
    var mode_name = fn_text(a[unsafe_offset=_A_MODE], q[unsafe_offset=_Q_MODE_LENGTH])
    var xf = image_arg32(x)
    # :424 / :438: resample, box or reducing_gap given (not None)
    var pil_set = q[unsafe_offset=_Q_RESAMPLE_FORM] != _FORM_NONE or q[unsafe_offset=_Q_BOX_FORM] != _FORM_NONE or fn_given(q, _Q_GAP_GIVEN)
    if convention == 0:
        if pil_set:
            raise Error("ValueError: " + where + ": resample, box and reducing_gap apply to convention='pil' only")
        _skimage_zoom(fields, in_d, out_d, x.dtype, xf, a, q, f, mode_name, where)
        xf.keep()  # read through its address above
        return
    # the skimage-only options must keep their defaults under the other conventions (:429-436: any mode text but
    # 'reflect', a known spelling or not, is "set")
    var skimage_set = (fn_given(q, _Q_ORDER_GIVEN) or fn_given(q, _Q_AA_GIVEN) or q[unsafe_offset=_Q_L2_FORM] != _FORM_NONE
                       or mode_name != "reflect" or f[unsafe_offset=_F_CVAL] != Float64(0) or q[unsafe_offset=_Q_CLIP] == 0
                       or q[unsafe_offset=_Q_PRESERVE] != 0)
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
        var y = _out(fields, out_d, where)
        _run(fields, a, IMG_OP_AREA, [xf.address, y], ints, List[Float64](), xf.bit(0))
        xf.keep()
        return
    # Pillow (PIL/Image.py:2401: the reducing_gap check comes before the box)
    var has_gap = fn_given(q, _Q_GAP_GIVEN)
    var gap = f[unsafe_offset=_F_GAP] if has_gap else Float64(0)
    if has_gap and not (gap >= Float64(1)):
        raise Error("ValueError: " + where + ": reducing_gap must be 1.0 or greater")
    var filt = _pil_filter(q, where)
    var box0 = List[Float64](length=IMG_MAX_RANK, fill=Float64(0))
    var box1 = List[Float64](length=IMG_MAX_RANK, fill=Float64(0))
    for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        box1[k] = Float64(in_d[k])
    var box_form = q[unsafe_offset=_Q_BOX_FORM]
    if box_form != _FORM_NONE:
        # :463-482; a value that is not a sequence is one item (`_img_items`), which no box rule takes
        var items = fn_numbers(a[unsafe_offset=_A_L3], q[unsafe_offset=_Q_N3]) if box_form == _FORM_SEQUENCE else List[Float64]()
        var count = len(items) if box_form == _FORM_SEQUENCE else 1
        if spatial == 2 and count == 4:
            # Pillow's (left, upper, right, lower): axis 1 is x, axis 0 is y
            box0[1] = items[0]
            box0[0] = items[1]
            box1[1] = items[2]
            box1[0] = items[3]
        elif count == 2 * spatial and box_form == _FORM_SEQUENCE:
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
    var y = _out(fields, out_d, where)
    _run(fields, a, IMG_OP_PIL_REDUCED if reduce else IMG_OP_PIL, [xf.address, y], ints, floats, xf.bit(0))
    xf.keep()


def _pil_filter(q: FnIntPtr, where: String) raises -> Int:
    """`_pil_filter` (:178-206) over the union's form: None (bicubic), a name (its code; 'mks2013' / 'mks2021'
    are refused at the row), an int (Pillow's code, refused in the door's int words). The form word says
    which: an int 106 is Pillow's unknown filter, never the name 'mks2013' (audit P3-F4: the lane's in-band codes)."""
    var form = q[unsafe_offset=_Q_RESAMPLE_FORM]
    if form == _FORM_NONE:
        return IMG_PIL_BICUBIC  # Pillow's default
    var code = fn_word_int(q, _Q_RESAMPLE)
    if form == _RESAMPLE_NAME:
        return code
    if code == 6 or code == 7:
        raise Error("ValueError: " + where + ": Pillow's MKS2013 and MKS2021 filters (codes 6 and 7) are not"
                    + " supported; use 'lanczos' or 'bicubic'")
    if code < 0 or code > 5:
        raise Error("ValueError: " + where + ": Unknown resampling filter (" + String(code) + ")")
    return code


def _rescale(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_rescale` (:548-590)."""
    var where = _where("rescale")
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "image", where)
    var in_d = x.dims.copy()
    var rank = len(in_d)
    var ch = _channel_axis(q, rank, "an image", where)
    var spatial = rank - (1 if ch >= 0 else 0)
    # :566-576: the door counts the items (`_img_items`): a number and a one-item sequence both broadcast
    var items = _items(q[unsafe_offset=_Q_L1_FORM], f[unsafe_offset=_F_L1], a[unsafe_offset=_A_L1], q[unsafe_offset=_Q_N1])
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
    var mode_name = fn_text(a[unsafe_offset=_A_MODE], q[unsafe_offset=_Q_MODE_LENGTH])
    var xf = image_arg32(x)
    _skimage_zoom(fields, in_d, out_d, x.dtype, xf, a, q, f, mode_name, where)
    xf.keep()


# ---------------------------------------------------------------------------------------------------- scipy


def _zoom(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_zoom` (:609-631)."""
    var where = _ndi_where("zoom")
    var order = _scipy_order(q[unsafe_offset=_Q_ORDER], 0, where)
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "input", where)
    var in_d = x.dims.copy()
    var rank = len(in_d)
    var zooms = _reals(q[unsafe_offset=_Q_L1_FORM], f[unsafe_offset=_F_L1], fn_numbers(a[unsafe_offset=_A_L1], q[unsafe_offset=_Q_N1]), rank, "zoom", where)
    var mode = q[unsafe_offset=_Q_MODE]
    var cval = f[unsafe_offset=_F_CVAL]
    var prefilter = q[unsafe_offset=_Q_PREFILTER] != 0
    var grid = q[unsafe_offset=_Q_GRID] != 0
    var out_d = img_zoom_out_dims(in_d, zooms, where)
    var ints = img_zoom_ints(in_d, out_d, order, mode, grid, prefilter)
    var floats = img_zoom_floats(cval)
    var xf = image_arg32(x)
    var y = _out(fields, out_d, where)
    _run(fields, a, IMG_OP_ZOOM, [xf.address, y], ints, floats, xf.bit(0))
    xf.keep()
    _like_input(fields, x)


def _map_coordinates(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_map_coordinates` (:634-666)."""
    var where = _ndi_where("map_coordinates")
    var order = _scipy_order(q[unsafe_offset=_Q_ORDER], 0, where)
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
    var mode = q[unsafe_offset=_Q_MODE]
    var cval = f[unsafe_offset=_F_CVAL]
    var prefilter = q[unsafe_offset=_Q_PREFILTER] != 0
    var ints = img_map_ints(x.dims, npts, order, mode, prefilter)
    var xf = image_arg32(x)
    var cf = image_arg32(c)
    var y = _out(fields, out_shape, where)
    _run(fields, a, IMG_OP_MAP_COORDINATES, [xf.address, cf.address, y], ints, [cval], xf.bit(0) | cf.bit(1))
    cf.keep()
    xf.keep()
    _like_input(fields, x)


def _spline_filter(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, one_axis: Bool) raises:
    """`_img_spline_filter` (:669-700) (spline_filter and spline_filter1d)."""
    var where = _ndi_where("spline_filter1d" if one_axis else "spline_filter")
    var order = _scipy_order(q[unsafe_offset=_Q_ORDER], 0, where)
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "input", where)
    var rank = x.rank()
    var mask = (1 << rank) - 1
    if one_axis:
        var axis = q[unsafe_offset=_Q_AXIS]
        if axis < -rank or axis >= rank:
            raise Error("ValueError: " + where + ": axis " + String(axis) + " is out of bounds for array of dimension "
                        + String(rank))
        if axis < 0:
            axis += rank
        mask = 1 << axis
    var mode = q[unsafe_offset=_Q_MODE]
    var ints = img_spline_ints(x.dims, order, mode, mask)
    var xf = image_arg32(x)
    var y = _out(fields, x.dims, where)
    _run(fields, a, IMG_OP_SPLINE_FILTER, [xf.address, y], ints, List[Float64](), xf.bit(0))
    xf.keep()
    _like_input(fields, x)


# ---------------------------------------------------------------------------------------------------- nnU-Net


def _resample(mut fields: ImageFields, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_img_resample_to_spacing` (:706-822)."""
    var where = _where("resample_to_spacing")
    var x = fn_array(a, q, _A_X, _Q_X, _Q_X_DTYPE)
    _admit(x, "data", where)
    var in_d = x.dims.copy()
    var rank = len(in_d)
    var ch = _channel_axis(q, rank, "data", where)
    var spatial = rank - (1 if ch >= 0 else 0)
    var cur = _reals(q[unsafe_offset=_Q_L1_FORM], f[unsafe_offset=_F_L1], fn_numbers(a[unsafe_offset=_A_L1], q[unsafe_offset=_Q_N1]), spatial, "current_spacing", where)
    var target = _reals(q[unsafe_offset=_Q_L2_FORM], f[unsafe_offset=_F_L2], fn_numbers(a[unsafe_offset=_A_L2], q[unsafe_offset=_Q_N2]), spatial, "new_spacing", where)
    for k in range(spatial):  # small-loop(the spatial axes)
        if not (cur[k] > Float64(0)) or not (target[k] > Float64(0)):
            raise Error("ValueError: " + where + ": spacings must be positive")
    var is_seg = q[unsafe_offset=_Q_IS_SEG] != 0
    var order = q[unsafe_offset=_Q_ORDER]
    var order_z = q[unsafe_offset=_Q_ORDER_Z]
    if order < 0 or order > 5 or order_z < 0 or order_z > 5:
        raise Error("ValueError: " + where + ": order and order_z must be in 0..5, got " + String(order) + " and "
                    + String(order_z))
    var thr = f[unsafe_offset=_F_THR]
    var sp = List[Int]()
    for k in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if k != ch:
            sp.append(k)
    var out_d = in_d.copy()
    for k in range(spatial):  # small-loop(the spatial axes)
        out_d[sp[k]] = img_spacing_length(cur[k], target[k], in_d[sp[k]])
    # force_separate_z: its absent-value flag, then Python's bool() of the value (a float 0.5 is True; audit P3-F4:
    # the lane packed the value as an int, truncating it, and read -1 as None)
    var forced_given = fn_given(q, _Q_FORCE_Z_GIVEN)
    var forced = forced_given and f[unsafe_offset=_F_FORCE_Z] != Float64(0)
    var z = img_separate_z(forced_given, forced, cur, target, thr, spatial)
    var sep = z >= 0
    var xf = image_arg32(x)
    var y = _out(fields, out_d, where)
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
        _run(fields, a, IMG_OP_LABELS, [xf.address, y], ints, List[Float64](), xf.bit(0))
        xf.keep()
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
    _run(fields, a, IMG_OP_ZOOM, [xf.address, y], ints, floats, xf.bit(0))
    xf.keep()


def image_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The image functions' typed entry (module note). One call per public call; the column's table does the work;
    the result word is the RESULT this entry mints (field "out")."""
    try:
        if (na != IMAGE_FN_ADDRESSES or np != IMAGE_FN_INTS or nf != IMAGE_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: image function entry: the request layout differs")
        var q = FnIntPtr(unsafe_from_address=pp)
        var a = FnIntPtr(unsafe_from_address=aa)
        # lane w912: an array lent on the device is answered there, unless the caller gave `output`, or (lane w912a: float64
        # points on the host beside lent coordinates) the answer is widened to float64 on the host (`_like_input`)
        var fields = _fields((on_device(q[unsafe_offset=_Q_X_DTYPE]) or on_device(q[unsafe_offset=_Q_C_DTYPE])) and a[unsafe_offset=_A_OUTPUT] == 0
                             and q[unsafe_offset=_Q_X_DTYPE] != FN_F64)
        var f = FnF64Ptr(unsafe_from_address=ff)
        if operation == IMAGE_FN_RESIZE:
            _resize(fields, a, q, f)
        elif operation == IMAGE_FN_RESCALE:
            _rescale(fields, a, q, f)
        elif operation == IMAGE_FN_ZOOM:
            _zoom(fields, a, q, f)
        elif operation == IMAGE_FN_MAP_COORDINATES:
            _map_coordinates(fields, a, q, f)
        elif operation == IMAGE_FN_SPLINE_FILTER:
            _spline_filter(fields, a, q, False)
        elif operation == IMAGE_FN_SPLINE_FILTER1D:
            _spline_filter(fields, a, q, True)
        elif operation == IMAGE_FN_RESAMPLE:
            _resample(fields, a, q, f)
        else:
            raise Error("RuntimeError: unknown image function " + String(operation))
        if a[unsafe_offset=_A_OUTPUT] != 0:
            ndi_land(fields.fields.fields, "out", fn_array(a, q, _A_OUTPUT, _Q_OUTPUT, _Q_OUTPUT + 9),
                     "RuntimeError: output shape not correct")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
