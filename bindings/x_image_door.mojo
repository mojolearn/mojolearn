# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DOOR OF python/mojolearn/image.py (lane image-resample, 2026-11-29): resize, rescale, zoom, map_coordinates,
# spline_filter, spline_filter1d and resample_to_spacing, ONE native call each: `x_image_call(op, args, context)`,
# compiled into both image bindings (`_mojolearn_x_image`, `_mojolearn_x_image_host`; the form of lane fft-1's
# bindings/x_fft_door.mojo). image.py connects the entry once, at import, and passes an operation code
# (`IMG_DOOR_*` below, literals there). The operation codes belong to this door alone: no existing dispatch chain
# reads them, so no existing call makes one more compare.
#
# UNPACK / RUN / PACK. Each function admits its Python arguments (the image through the one admission path,
# bindings/admitted_input_unpack.mojo, as C-order float32 words; every option through exact scalar admission,
# `host_inference_scalar`), makes the references' refusals in their order, works out every length, scale, order and
# mode word, and hands them to the image binding's typed table "mojolearn.image.v1" (image/image_plan.mojo) with the
# GIL released (RUN holds no Python object). The result is a new float32 `mojolearn.Array` the kernels fill in full
# (PACK). No Python callback, no Python arithmetic on data.
#
# Reference semantics (the docstrings of python/mojolearn/image.py say the same to users):
#   resize / rescale, convention 'skimage'  skimage.transform.resize / rescale: order (None: 0 for bool, else 1),
#       mode ('constant', 'edge', 'symmetric', 'reflect', 'wrap', translated to scipy's grid modes), cval, clip
#       (the input's range, widened to cval under 'constant'), preserve_range (integers to [0, 1] / [-1, 1] when
#       False and order > 0), anti_aliasing (default: downsampling and not a bool or an order-0 integer image),
#       anti_aliasing_sigma (default max(0, (factor - 1) / 2)); then scipy zoom with grid_mode=True.
#   resize, convention 'pil'  Pillow Image.resize on float ('F') images, every resized axis in turn from the last:
#       resample (None: bicubic), box, reducing_gap (Pillow's reduce, then the resize; lane ref-gaps-2).
#   resize, convention 'area'  torch interpolate(mode='area'): adaptive average windows.
#   zoom, map_coordinates, spline_filter, spline_filter1d  scipy.ndimage, orders 0..5 with the spline prefilter,
#       modes reflect, grid-mirror, mirror, nearest, constant, grid-constant, wrap, grid-wrap.
#   resample_to_spacing  nnU-Net v2 `resample_data_or_seg_to_spacing`: the new shape round(old / new * n), the
#       separate-z rule (anisotropy above the threshold: in-plane with `order`, out of plane with `order_z`, mode
#       'nearest'), the label path of `resize_segmentation` for is_seg.
# Every output is float32 (the references keep an integer input's dtype or compute in float64): FIXED.
# Defines read here: none.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_get, py_type
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_is_array
from bindings.classical_pandas_door import classical_admit_value
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admitted_typed_once, admitted_typed_c, admitted_unfilled, admitted_shape_tuple,
    classical_view,
)
from bindings.admitted_input_run import _typed_kind
from core.cast_in import CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT, CAST_KIND_BOOL
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.native_loaded_module_door import native_loaded_module
from bindings.family_common_unpack import family_repr, family_type_name, family_is_str
from bindings.linalg_keys_unpack import linalg_keys
from core.function_device import FunctionDevice, function_device_default
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from image.resample_body import (
    IMG_MAX_RANK, IMG_MODE_NEAREST, IMG_MODE_WRAP, IMG_MODE_REFLECT, IMG_MODE_MIRROR, IMG_MODE_CONSTANT,
    IMG_MODE_GRID_WRAP, IMG_MODE_GRID_CONSTANT, IMG_FMODE_NEAREST, IMG_FMODE_WRAP, IMG_FMODE_REFLECT,
    IMG_FMODE_MIRROR, IMG_FMODE_CONSTANT, IMG_RULE_GRID, IMG_RULE_ALIGNED, IMG_PIL_NEAREST, IMG_PIL_LANCZOS,
    IMG_PIL_BILINEAR, IMG_PIL_BICUBIC, IMG_PIL_BOX, IMG_PIL_HAMMING, IMG_PIL_MAX_TAPS, img_pil_support,
)
from image.image_plan import (
    IMG_OPERATIONS, IMG_OP_ZOOM, IMG_OP_MAP_COORDINATES, IMG_OP_SPLINE_FILTER, IMG_OP_PIL, IMG_OP_AREA,
    IMG_OP_LABELS, IMAGE_NATIVE_ABI_NAME, img_pil_ksize, IMG_GAUSS_MAX_RADIUS, img_gauss_radius,
    IMG_OP_PIL_REDUCED,
)

# The operation codes python/mojolearn/image.py passes (literals there, in this order).
comptime IMG_DOOR_RESIZE = 1
comptime IMG_DOOR_RESCALE = 2
comptime IMG_DOOR_ZOOM = 3
comptime IMG_DOOR_MAP_COORDINATES = 4
comptime IMG_DOOR_SPLINE_FILTER = 5
comptime IMG_DOOR_SPLINE_FILTER1D = 6
comptime IMG_DOOR_RESAMPLE_TO_SPACING = 7

#: The image binding and its table's factory entry (bindings/_mojolearn_x_image.mojo).
comptime IMG_BINDING = "_mojolearn_x_image"
#: Both columns exist (the device image and its host twin), so device="cpu" beside a GPU set runs the host image.
comptime IMG_HAS_GPU = True
comptime IMG_HAS_CPU = True
#: The kernels index with 32-bit words: an array of more elements is refused by name.
comptime IMG_MAX_ELEMENTS = 2147483647


# ---------------------------------------------------------------------------------------------------- scalars


def _where(name: String) -> String:
    return "mojolearn.image." + name


def _img_int(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Int:
    var b = native_loaded_module("builtins")
    if py_type(v) is b.bool or py_type(v) is b.float or family_is_str(v) or v is None:
        raise Error("TypeError: " + where + ": " + what + " must be an int, got " + family_type_name(v))
    host_inference_scalar(v, context)
    return Int(py=v)


def _img_real(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Float64:
    var b = native_loaded_module("builtins")
    if py_type(v) is b.bool or family_is_str(v) or v is None:
        raise Error("TypeError: " + where + ": " + what + " must be a real number, got " + family_type_name(v))
    host_inference_scalar(v, context)
    return Float64(py=v)


def _img_flag(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Bool:
    if v is None or family_is_str(v):
        raise Error("TypeError: " + where + ": " + what + " must be True or False, got " + family_type_name(v))
    host_inference_scalar(v, context, True)
    return Bool(py=v)


def _img_str(v: PythonObject, what: String, where: String) raises -> String:
    if not family_is_str(v):
        raise Error("TypeError: " + where + ": " + what + " must be a string, got " + family_type_name(v))
    return String(py=v)


def _img_is_seq(v: PythonObject, context: PythonObject) raises -> Bool:
    var b = native_loaded_module("builtins")
    var cls = py_type(v)
    if cls is b.tuple or cls is b.list:
        return True
    var nk = linalg_keys()
    if cls is py_get(context, nk[].k_ndarray):
        if Int(py=v.ndim) != 1:
            return False
        return True
    return False


def _img_items(v: PythonObject, context: PythonObject) raises -> List[PythonObject]:
    """The items of a tuple, list or 1-D ndarray; a scalar is one item."""
    var out = List[PythonObject]()
    if not _img_is_seq(v, context):
        out.append(v)
        return out^
    var n = len(v)
    for i in range(n):  # driver-loop: over a per-axis parameter's items (at most a few)
        var item = v[i]
        out.append(item)
    return out^


def _img_reals(v: PythonObject, n: Int, what: String, where: String, context: PythonObject) raises -> List[Float64]:
    """A scalar broadcast to `n` axes, or one value per axis (scipy `_normalize_sequence`)."""
    var items = _img_items(v, context)
    var out = List[Float64]()
    if len(items) == 1 and not _img_is_seq(v, context):
        var x = _img_real(items[0], what, where, context)
        for _ in range(n):  # small-loop(rank <= IMG_MAX_RANK)
            out.append(x)
        return out^
    if len(items) != n:
        raise Error("RuntimeError: " + where + ": " + what + " must have length equal to the input rank " + String(n)
                    + ", got " + String(len(items)))
    for i in range(n):  # small-loop(rank <= IMG_MAX_RANK)
        out.append(_img_real(items[i], what, where, context))
    return out^


def _img_round_half_even(x: Float64) -> Int:
    """Python's round() of a non-negative float64 (half to even)."""
    var r = Int(x)
    var d = x - Float64(r)
    if d > Float64(0.5):
        return r + 1
    if d < Float64(0.5):
        return r
    return r if r % 2 == 0 else r + 1


# ---------------------------------------------------------------------------------------------------- modes


def _scipy_mode(v: PythonObject, where: String) raises -> Int:
    var m = _img_str(v, "mode", where)
    if m == "nearest":
        return IMG_MODE_NEAREST
    if m == "wrap":
        return IMG_MODE_WRAP
    if m == "reflect" or m == "grid-mirror":
        return IMG_MODE_REFLECT
    if m == "mirror":
        return IMG_MODE_MIRROR
    if m == "constant":
        return IMG_MODE_CONSTANT
    if m == "grid-wrap":
        return IMG_MODE_GRID_WRAP
    if m == "grid-constant":
        return IMG_MODE_GRID_CONSTANT
    raise Error("RuntimeError: " + where + ": boundary mode not supported: " + family_repr(v) + " (reflect, grid-mirror,"
                + " mirror, nearest, constant, grid-constant, wrap, grid-wrap)")


def _skimage_mode(m: String, where: String, mut fmode: Int) raises -> Int:
    """skimage `_to_ndimage_mode` (the numpy.pad names) with scipy's grid modes, and its filter mode."""
    if m == "constant":
        fmode = IMG_FMODE_CONSTANT
        return IMG_MODE_GRID_CONSTANT
    if m == "edge":
        fmode = IMG_FMODE_NEAREST
        return IMG_MODE_NEAREST
    if m == "symmetric":
        fmode = IMG_FMODE_REFLECT
        return IMG_MODE_REFLECT
    if m == "reflect":
        fmode = IMG_FMODE_MIRROR
        return IMG_MODE_MIRROR
    if m == "wrap":
        fmode = IMG_FMODE_WRAP
        return IMG_MODE_GRID_WRAP
    raise Error("ValueError: " + where + ": Unknown mode, or cannot translate mode. The mode should be one of"
                + " 'constant', 'edge', 'symmetric', 'reflect', or 'wrap'. Got " + m)


def _pil_filter(v: PythonObject, where: String, context: PythonObject) raises -> Int:
    if v is None:
        return IMG_PIL_BICUBIC
    if family_is_str(v):
        var s = String(py=v)
        if s == "nearest":
            return IMG_PIL_NEAREST
        if s == "box":
            return IMG_PIL_BOX
        if s == "bilinear":
            return IMG_PIL_BILINEAR
        if s == "hamming":
            return IMG_PIL_HAMMING
        if s == "bicubic":
            return IMG_PIL_BICUBIC
        if s == "lanczos":
            return IMG_PIL_LANCZOS
        if s == "mks2013" or s == "mks2021":
            raise Error("ValueError: " + where + ": Pillow's MKS2013 and MKS2021 filters (PIL/Image.py:153-164) are"
                        + " not supported; use 'lanczos' or 'bicubic'")
        raise Error("ValueError: " + where + ": resample must be one of 'nearest', 'box', 'bilinear', 'hamming',"
                    + " 'bicubic', 'lanczos' or Pillow's code 0..5, got " + family_repr(v))
    var code = _img_int(v, "resample", where, context)
    if code == 6 or code == 7:
        raise Error("ValueError: " + where + ": Pillow's MKS2013 and MKS2021 filters (codes 6 and 7) are not"
                    + " supported; use 'lanczos' or 'bicubic'")
    if code < 0 or code > 5:
        raise Error("ValueError: " + where + ": Unknown resampling filter (" + String(code) + ")")
    return code


# ---------------------------------------------------------------------------------------------------- arrays


def _img_admit(source: PythonObject, what: String, where: String, context: PythonObject, mut kind: Int,
               mut item: Int) raises -> AdmittedBuf:
    """One array argument as C-order float32 words (borrowed when it already is), its element kind and item size
    read once from the admitted view; rank 1..IMG_MAX_RANK, at least one element."""
    var nk = linalg_keys()
    classical_admit_value(source, context)
    var value = source
    if not classical_is_array(value, context) and py_type(value) is not py_get(context, nk[].k_ndarray):
        value = classical_view(value, context, what)
    var pin = AdmittedTypedPin()
    var view = admitted_typed_once(value, context, pin, True)
    var rank = len(view.shape)
    if rank < 1 or rank > IMG_MAX_RANK:
        raise Error("ValueError: " + where + ": " + what + " must have 1 to " + String(IMG_MAX_RANK)
                    + " dimensions, got " + String(rank))
    var n = view.count()
    if n == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty, shape "
                    + family_repr(admitted_shape_tuple(view.shape)))
    if n > IMG_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": " + what + " has " + String(n) + " elements; at most "
                    + String(IMG_MAX_ELEMENTS) + " are supported")
    kind = _typed_kind(view, item)
    if kind < 0:
        raise Error("TypeError: " + where + ": " + what + " must be a numeric array")
    return admitted_typed_c(view, pin^, "<f4", what, context)


def _img_dims_words(mut ints: List[Int], d: List[Int]):
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(d[a] if a < len(d) else 1)


def _img_pad5(d: List[Int]) -> List[Int]:
    var out = List[Int](length=IMG_MAX_RANK, fill=1)
    for a in range(len(d)):  # small-loop(rank <= IMG_MAX_RANK)
        out[a] = d[a]
    return out^


def _img_count(d: List[Int]) -> Int:
    var n = 1
    for a in range(len(d)):  # small-loop(rank <= IMG_MAX_RANK)
        n *= d[a]
    return n


def _img_out(shape: List[Int], where: String, context: PythonObject) raises -> AdmittedBuf:
    var n = _img_count(shape)
    if n > IMG_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": the output would have " + String(n) + " elements; at most "
                    + String(IMG_MAX_ELEMENTS) + " are supported")
    return admitted_unfilled(shape, "<f4", context)


# ---------------------------------------------------------------------------------------------------- RUN


def _img_provider(args: PythonObject, where: String, context: PythonObject) raises -> PythonObject:
    """The image table of the binding this call runs on: the last argument is `device`, the one before it
    `numeric_mode` (read once, after every refusal of the call's own arguments)."""
    var last = len(args) - 1
    var device = function_device_default()
    if args[last] is not None:
        device = function_device_admit(args[last], where, IMG_HAS_GPU, IMG_HAS_CPU, context,
                                       native_loaded_module("builtins"))
    var binding = estimator_binding_device(device, args[last - 1], IMG_BINDING, context, True)
    return neural_descriptor_connect_once(binding, "image_native_api_v1", IMAGE_NATIVE_ABI_NAME, IMG_OPERATIONS)


def _img_run(provider: PythonObject, op: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises:
    """One operation of the table with the GIL released; the kernel's own refusal propagates unchanged."""
    _ = neural_descriptor_execute(provider, op, addresses, ints, floats)


def _identity_ok(order: Int, prefilter: Bool, mode: Int) -> Bool:
    """Whether an axis whose length does not change may be read as the identity (exactly the interpolating
    spline at the grid points): order <= 1, or a prefiltered spline, in every mode but scipy's legacy 'wrap'
    (its prefilter assumes a mirror boundary its taps do not follow, so even a unit zoom changes the edges)."""
    return (order <= 1 or prefilter) and mode != IMG_MODE_WRAP


# ---------------------------------------------------------------------------------------------------- skimage


def _skimage_zoom(in_d: List[Int], out_d: List[Int], order_obj: PythonObject,
                  mode_obj: PythonObject, cval_obj: PythonObject, clip_obj: PythonObject, pr_obj: PythonObject,
                  aa_obj: PythonObject, sigma_obj: PythonObject, var x: AdmittedBuf, kind: Int, item: Int,
                  args: PythonObject, where: String, context: PythonObject) raises -> PythonObject:
    """skimage resize after the output shape is known (resize and rescale): every refusal, the defaults, then the
    zoom operation."""
    var rank = len(in_d)
    var is_bool = kind == CAST_KIND_BOOL
    var is_int = kind == CAST_KIND_SIGNED or kind == CAST_KIND_UNSIGNED
    # _validate_interpolation_order
    var order: Int
    if order_obj is None:
        order = 0 if is_bool else 1
    else:
        order = _img_int(order_obj, "order", where, context)
        if order < 0 or order > 5:
            raise Error("ValueError: " + where + ": Spline interpolation order has to be in the range 0-5.")
    if is_bool and order != 0:
        raise Error("ValueError: " + where + ": Input image dtype is bool. Interpolation is not defined with bool data"
                    + " type. Please set order to 0 or explicitly cast input image to another data type.")
    var mode_name = _img_str(mode_obj, "mode", where)
    var fmode = 0
    var mode = _skimage_mode(mode_name, where, fmode)
    var cval = _img_real(cval_obj, "cval", where, context)
    var clip = _img_flag(clip_obj, "clip", where, context)
    var preserve_range = _img_flag(pr_obj, "preserve_range", where, context)
    var down = False
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if out_d[a] < in_d[a]:
            down = True
    var aa: Bool
    if aa_obj is None:
        aa = (not is_bool) and not (is_int and order == 0) and down
    else:
        aa = _img_flag(aa_obj, "anti_aliasing", where, context)
    if is_bool and aa:
        raise Error("ValueError: " + where + ": anti_aliasing must be False for boolean images")
    var sigma = List[Float64](length=IMG_MAX_RANK, fill=Float64(0))
    if aa:
        if sigma_obj is None:
            for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
                var factor = Float64(in_d[a]) / Float64(out_d[a])
                var s = (factor - Float64(1)) / Float64(2)
                sigma[a] = s if s > Float64(0) else Float64(0)
        else:
            var given = _img_items(sigma_obj, context)
            if len(given) != 1 and len(given) != rank:
                raise Error("ValueError: " + where + ": anti_aliasing_sigma must be a scalar or have one value per"
                            + " axis (" + String(rank) + "), got " + String(len(given)))
            for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
                var s = _img_real(given[0] if len(given) == 1 else given[a], "anti_aliasing_sigma", where, context)
                if s < Float64(0):
                    raise Error("ValueError: " + where + ": Anti-aliasing standard deviation must be greater than or"
                                + " equal to zero")
                sigma[a] = s
        for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            if sigma[a] > Float64(1e-15) and img_gauss_radius(sigma[a]) > IMG_GAUSS_MAX_RADIUS:
                raise Error("ValueError: " + where + ": anti_aliasing_sigma " + String(sigma[a]) + " is too large")
    # convert_to_float: integers to [0, 1] (unsigned) or [-1, 1] (signed) when order > 0 and the range is not kept
    var in_scale = Float64(1)
    var in_offset = Float64(0)
    if order > 0 and not preserve_range and is_int:
        # 2^bits - 1: the unsigned range (imax), and imax - imin for a signed type
        var span = Float64(1)
        for _ in range(8 * item):  # small-loop(the item's bits, at most 64)
            span = span * Float64(2)
        span = span - Float64(1)
        if kind == CAST_KIND_UNSIGNED:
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
    _img_dims_words(ints, in_d)
    _img_dims_words(ints, out_d)  # the intermediate lengths (unused with one stage)
    _img_dims_words(ints, out_d)
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): stage 1 orders, identity where unchanged
        if a >= rank:
            ints.append(-1)
        elif in_d[a] == out_d[a] and _identity_ok(order, True, mode):
            ints.append(-1)
        else:
            ints.append(order)
    for _ in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): no stage 2
        ints.append(-1)
    var floats = List[Float64]()
    floats.append(cval)
    floats.append(in_scale)
    floats.append(in_offset)
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        floats.append(sigma[a] if aa else Float64(0))
    var y = _img_out(out_d, where, context)
    var provider = _img_provider(args, where, context)
    _img_run(provider, IMG_OP_ZOOM, [x.addr, y.addr], ints, floats)
    _ = x^  # read in place by the run above
    return y.keep


def _img_output_shape(v: PythonObject, rank: Int, mut in_d: List[Int], mut k_out: Int, where: String,
                      context: PythonObject) raises -> List[Int]:
    """skimage `_preprocess_resize_output_shape`: the output lengths, the input's lengths extended by trailing 1s
    when the output has more axes, the channel axis appended when it has one fewer. `k_out`: the number of axes
    the caller named (the resized axes)."""
    if not _img_is_seq(v, context):
        raise Error("TypeError: " + where + ": output_shape must be a sequence of ints, got " + family_type_name(v))
    var items = _img_items(v, context)
    var k = len(items)
    k_out = k
    var out = List[Int]()
    for i in range(k):  # small-loop(the output's axes, at most IMG_MAX_RANK)
        var n = _img_int(items[i], "output_shape", where, context)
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


def _img_resize(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: binding slot, image, output_shape, order, mode, cval, clip, preserve_range, anti_aliasing,
    anti_aliasing_sigma, convention, resample, box, reducing_gap, numeric_mode, device."""
    var where = _where("resize")
    var convention = _img_str(args[10], "convention", where)
    if convention != "skimage" and convention != "pil" and convention != "area":
        raise Error("ValueError: " + where + ": convention must be 'skimage', 'pil' or 'area', got "
                    + family_repr(args[10]))
    var kind = 0
    var item = 0
    var x = _img_admit(args[1], "image", where, context, kind, item)
    var in_d = x.shape.copy()
    var spatial = 0
    var out_d = _img_output_shape(args[2], len(in_d), in_d, spatial, where, context)
    var rank = len(out_d)
    if convention == "skimage":
        if args[11] is not None or args[12] is not None or args[13] is not None:
            raise Error("ValueError: " + where + ": resample, box and reducing_gap apply to convention='pil' only")
        return _skimage_zoom(in_d, out_d, args[3], args[4], args[5], args[6], args[7], args[8], args[9],
                             x^, kind, item, args, where, context)
    # the skimage-only options must keep their defaults under the other conventions
    var skimage_set = (args[3] is not None or args[8] is not None or args[9] is not None
                       or _img_str(args[4], "mode", where) != "reflect"
                       or _img_real(args[5], "cval", where, context) != Float64(0)
                       or not _img_flag(args[6], "clip", where, context)
                       or _img_flag(args[7], "preserve_range", where, context))
    if skimage_set:
        raise Error("ValueError: " + where + ": order, mode, cval, clip, preserve_range, anti_aliasing and"
                    + " anti_aliasing_sigma apply to convention='skimage' only")
    if convention == "area":
        if args[11] is not None or args[12] is not None or args[13] is not None:
            raise Error("ValueError: " + where + ": resample, box and reducing_gap apply to convention='pil' only")
        var ints = List[Int]()
        ints.append(rank)
        _img_dims_words(ints, in_d)
        _img_dims_words(ints, out_d)
        var y = _img_out(out_d, where, context)
        var provider = _img_provider(args, where, context)
        _img_run(provider, IMG_OP_AREA, [x.addr, y.addr], ints, List[Float64]())
        _ = x^
        return y.keep
    # Pillow (PIL/Image.py:2401: the reducing_gap check comes before the box)
    var gap = Float64(0)
    var has_gap = args[13] is not None
    if has_gap:
        gap = _img_real(args[13], "reducing_gap", where, context)
        if not (gap >= Float64(1)):
            raise Error("ValueError: " + where + ": reducing_gap must be 1.0 or greater")
    var filt = _pil_filter(args[11], where, context)
    if kind == CAST_KIND_BOOL:
        filt = IMG_PIL_NEAREST  # Pillow resizes a mode "1" image with NEAREST whatever the filter
    var box0 = List[Float64](length=IMG_MAX_RANK, fill=Float64(0))
    var box1 = List[Float64](length=IMG_MAX_RANK, fill=Float64(0))
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        box1[a] = Float64(in_d[a])
    if args[12] is not None:
        var items = _img_items(args[12], context)
        if spatial == 2 and len(items) == 4:
            # Pillow's (left, upper, right, lower): axis 1 is x, axis 0 is y
            box0[1] = _img_real(items[0], "box", where, context)
            box0[0] = _img_real(items[1], "box", where, context)
            box1[1] = _img_real(items[2], "box", where, context)
            box1[0] = _img_real(items[3], "box", where, context)
        elif len(items) == 2 * spatial:
            for a in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
                box0[a] = _img_real(items[2 * a], "box", where, context)
                box1[a] = _img_real(items[2 * a + 1], "box", where, context)
        else:
            raise Error("ValueError: " + where + ": box must be (left, upper, right, lower) for a 2-D image or one"
                        + " (start, stop) pair per resized axis, flattened")
        for a in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
            if box0[a] < Float64(0) or box1[a] > Float64(in_d[a]):
                raise Error("ValueError: " + where + ": box can't exceed original image size")
            if box1[a] <= box0[a]:
                raise Error("ValueError: " + where + ": box can't be empty")
    # reducing_gap (PIL/Image.py:2422-2438, every resized axis as Pillow's x and y): factor
    # int(box extent / size / gap) or 1; when any factor exceeds 1, `reduce` over the safe box (_get_safe_box,
    # :2310-2330: the box widened by (support - 0.5) * scale, int() / ceil, clamped to the image), then the box in
    # the reduced image's coordinates
    var reduce = False
    var fac = List[Int](length=IMG_MAX_RANK, fill=1)
    var rb0 = List[Int](length=IMG_MAX_RANK, fill=0)
    var rb1 = List[Int](length=IMG_MAX_RANK, fill=1)
    var red_d = in_d.copy()
    if has_gap and filt != IMG_PIL_NEAREST:
        for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            rb1[a] = in_d[a]
            if a < spatial:
                var k = Int((box1[a] - box0[a]) / Float64(out_d[a]) / gap)
                fac[a] = k if k > 0 else 1
                if fac[a] > 1:
                    reduce = True
    if reduce:
        var fs = Float64(img_pil_support(filt)) - Float64(0.5)
        for a in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
            var sup = fs * ((box1[a] - box0[a]) / Float64(out_d[a]))
            var lo = Int(box0[a] - sup)  # Python int(): toward zero
            rb0[a] = lo if lo > 0 else 0
            var hv = box1[a] + sup
            var hi = Int(hv)
            if Float64(hi) < hv:
                hi += 1  # math.ceil
            rb1[a] = hi if hi < in_d[a] else in_d[a]
            red_d[a] = (rb1[a] - rb0[a] + fac[a] - 1) // fac[a]
            box0[a] = (box0[a] - Float64(rb0[a])) / Float64(fac[a])
            box1[a] = (box1[a] - Float64(rb0[a])) / Float64(fac[a])
    var ints = List[Int]()
    ints.append(rank)
    ints.append(filt)
    _img_dims_words(ints, in_d)
    _img_dims_words(ints, out_d)
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        # the lengths the passes read: the reduced ones after a reduce (red_d is in_d otherwise)
        var need = a < rank and (out_d[a] != red_d[a] or box0[a] != Float64(0) or box1[a] != Float64(red_d[a]))
        ints.append(1 if need else 0)
        if need and filt != IMG_PIL_NEAREST:
            var ks = img_pil_ksize(red_d[a], out_d[a], Float32(box0[a]), Float32(box1[a]), img_pil_support(filt))
            if ks > IMG_PIL_MAX_TAPS:
                raise Error("ValueError: " + where + ": a downscale by " + String(Float64(red_d[a]) / Float64(out_d[a]))
                            + " on axis " + String(a) + " needs more than " + String(IMG_PIL_MAX_TAPS) + " taps")
    if reduce:
        _img_dims_words(ints, red_d)
        for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(fac[a])
        for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(rb0[a])
        for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(rb1[a] if a < rank else 1)
    var floats = List[Float64]()
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        floats.append(box0[a])
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        floats.append(box1[a])
    var y = _img_out(out_d, where, context)
    var provider = _img_provider(args, where, context)
    _img_run(provider, IMG_OP_PIL_REDUCED if reduce else IMG_OP_PIL, [x.addr, y.addr], ints, floats)
    _ = x^
    return y.keep


def _img_rescale(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: binding slot, image, scale, order, mode, cval, clip, preserve_range, anti_aliasing,
    anti_aliasing_sigma, channel_axis, numeric_mode, device."""
    var where = _where("rescale")
    var kind = 0
    var item = 0
    var x = _img_admit(args[1], "image", where, context, kind, item)
    var in_d = x.shape.copy()
    var rank = len(in_d)
    var ch = -1
    if args[10] is not None:
        ch = _img_int(args[10], "channel_axis", where, context)
        if ch < -rank or ch >= rank:
            raise Error("ValueError: " + where + ": channel_axis " + String(ch) + " is out of bounds for an image of "
                        + String(rank) + " dimensions")
        if ch < 0:
            ch += rank
    var spatial = rank - (1 if ch >= 0 else 0)
    var items = _img_items(args[2], context)
    var scales = List[Float64]()
    if len(items) == 1:
        var s = _img_real(items[0], "scale", where, context)
        for _ in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
            scales.append(s)
    elif len(items) == spatial:
        for i in range(spatial):  # small-loop(rank <= IMG_MAX_RANK)
            scales.append(_img_real(items[i], "scale", where, context))
    else:
        raise Error("ValueError: " + where + ": Supply a single scale, or one value per spatial axis")
    var out_d = List[Int]()
    var k = 0
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if a == ch:
            out_d.append(in_d[a])
            continue
        var s = scales[k]
        k += 1
        if not (s > Float64(0)):
            raise Error("ValueError: " + where + ": scale must be positive, got " + String(s))
        var n = _img_round_half_even(s * Float64(in_d[a]))
        out_d.append(n if n > 1 else 1)
    return _skimage_zoom(in_d, out_d, args[3], args[4], args[5], args[6], args[7], args[8], args[9], x^,
                         kind, item, args, where, context)


# ---------------------------------------------------------------------------------------------------- scipy


def _scipy_order(v: PythonObject, lo: Int, where: String, context: PythonObject) raises -> Int:
    var order = _img_int(v, "order", where, context)
    if order < lo or order > 5:
        raise Error("RuntimeError: " + where + ": spline order not supported (" + String(lo) + "..5), got "
                    + String(order))
    return order


def _scipy_output(v: PythonObject, where: String) raises:
    if v is not None:
        raise Error("ValueError: " + where + ": output must be None; the result is a new float32 Array")


def _img_zoom(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: binding slot, input, zoom, output, order, mode, cval, prefilter, grid_mode, numeric_mode, device."""
    var where = _where("zoom")
    var kind = 0
    var item = 0
    var order = _scipy_order(args[4], 0, where, context)
    var x = _img_admit(args[1], "input", where, context, kind, item)
    _scipy_output(args[3], where)
    var in_d = x.shape.copy()
    var rank = len(in_d)
    var zooms = _img_reals(args[2], rank, "zoom", where, context)
    var mode = _scipy_mode(args[5], where)
    var cval = _img_real(args[6], "cval", where, context)
    var prefilter = _img_flag(args[7], "prefilter", where, context)
    var grid = _img_flag(args[8], "grid_mode", where, context)
    var out_d = List[Int]()
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if not (zooms[a] > Float64(0)):
            raise Error("ValueError: " + where + ": zoom must be positive, got " + String(zooms[a]))
        var n = _img_round_half_even(Float64(in_d[a]) * zooms[a])
        if n < 1:
            raise Error("ValueError: " + where + ": zoom " + String(zooms[a]) + " gives an empty axis " + String(a))
        out_d.append(n)
    var ints = List[Int]()
    ints.append(rank)
    ints.append(mode)
    ints.append(IMG_RULE_GRID if grid else IMG_RULE_ALIGNED)
    ints.append(1 if prefilter else 0)
    ints.append(0)  # no clip
    ints.append(0)
    ints.append(0)
    ints.append(1)
    ints.append(mode)
    ints.append(0)
    _img_dims_words(ints, in_d)
    _img_dims_words(ints, out_d)
    _img_dims_words(ints, out_d)
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        if a >= rank or (in_d[a] == out_d[a] and _identity_ok(order, prefilter, mode)):
            ints.append(-1)
        else:
            ints.append(order)
    for _ in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(-1)
    var floats = List[Float64]()
    floats.append(cval)
    floats.append(Float64(1))
    floats.append(Float64(0))
    for _ in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        floats.append(Float64(0))
    var y = _img_out(out_d, where, context)
    var provider = _img_provider(args, where, context)
    _img_run(provider, IMG_OP_ZOOM, [x.addr, y.addr], ints, floats)
    _ = x^
    return y.keep


def _img_map_coordinates(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: binding slot, input, coordinates, output, order, mode, cval, prefilter, numeric_mode, device."""
    var where = _where("map_coordinates")
    var kind = 0
    var item = 0
    var order = _scipy_order(args[4], 0, where, context)
    var x = _img_admit(args[1], "input", where, context, kind, item)
    var ck = 0
    var ci = 0
    var c = _img_admit(args[2], "coordinates", where, context, ck, ci)
    if ck == CAST_KIND_BOOL:
        raise Error("TypeError: " + where + ": coordinates must be numeric, not bool")
    _scipy_output(args[3], where)
    var rank = len(x.shape)
    if len(c.shape) < 2:
        raise Error("RuntimeError: " + where + ": input and output rank must be > 0 (coordinates must have shape"
                    + " (input.ndim, ...))")
    if c.shape[0] != rank:
        raise Error("RuntimeError: " + where + ": invalid shape for coordinate array")
    var out_shape = List[Int]()
    for a in range(1, len(c.shape)):  # small-loop(the coordinates' rank)
        out_shape.append(c.shape[a])
    var npts = _img_count(out_shape)
    var mode = _scipy_mode(args[5], where)
    var cval = _img_real(args[6], "cval", where, context)
    var prefilter = _img_flag(args[7], "prefilter", where, context)
    var ints = List[Int]()
    ints.append(rank)
    ints.append(mode)
    ints.append(order)
    ints.append(1 if prefilter else 0)
    ints.append(npts)
    _img_dims_words(ints, x.shape)
    var y = _img_out(out_shape, where, context)
    var provider = _img_provider(args, where, context)
    _img_run(provider, IMG_OP_MAP_COORDINATES, [x.addr, c.addr, y.addr], ints, [cval])
    _ = c^
    _ = x^
    return y.keep


def _img_spline_filter(args: PythonObject, one_axis: Bool, context: PythonObject) raises -> PythonObject:
    """spline_filter args: binding slot, input, order, output, mode, numeric_mode, device.
    spline_filter1d args: binding slot, input, order, axis, output, mode, numeric_mode, device."""
    var where = _where("spline_filter1d" if one_axis else "spline_filter")
    # orders 0 and 1 on both (scipy.ndimage accepts 0..5 on spline_filter too: no prefilter, the input's values;
    # the same op and mask as spline_filter1d's) -- audit-api
    var order = _scipy_order(args[2], 0, where, context)
    var kind = 0
    var item = 0
    var x = _img_admit(args[1], "input", where, context, kind, item)
    var rank = len(x.shape)
    var mask = (1 << rank) - 1
    var mode_at = 4
    if one_axis:
        var axis = _img_int(args[3], "axis", where, context)
        if axis < -rank or axis >= rank:
            raise Error("ValueError: " + where + ": axis " + String(axis) + " is out of bounds for array of dimension "
                        + String(rank))
        if axis < 0:
            axis += rank
        mask = 1 << axis
        _scipy_output(args[4], where)
        mode_at = 5
    else:
        _scipy_output(args[3], where)
    var mode = _scipy_mode(args[mode_at], where)
    var ints = List[Int]()
    ints.append(rank)
    ints.append(mode)
    ints.append(order)
    ints.append(mask)
    _img_dims_words(ints, x.shape)
    var y = _img_out(x.shape, where, context)
    var provider = _img_provider(args, where, context)
    _img_run(provider, IMG_OP_SPLINE_FILTER, [x.addr, y.addr], ints, List[Float64]())
    _ = x^
    return y.keep


# ---------------------------------------------------------------------------------------------------- nnU-Net


def _lowres_axes(spacing: List[Float64]) -> List[Int]:
    """nnU-Net `get_lowres_axis`: the axes whose spacing is the largest (max / s == 1)."""
    var m = spacing[0]
    for a in range(len(spacing)):  # small-loop(the spatial axes)
        if spacing[a] > m:
            m = spacing[a]
    var out = List[Int]()
    for a in range(len(spacing)):  # small-loop(the spatial axes)
        if m / spacing[a] == Float64(1):
            out.append(a)
    return out^


def _anisotropic(spacing: List[Float64], thr: Float64) -> Bool:
    """nnU-Net `get_do_separate_z`: max(spacing) / min(spacing) > threshold."""
    var lo = spacing[0]
    var hi = spacing[0]
    for a in range(len(spacing)):  # small-loop(the spatial axes)
        if spacing[a] < lo:
            lo = spacing[a]
        if spacing[a] > hi:
            hi = spacing[a]
    return hi / lo > thr


def _img_resample_to_spacing(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: binding slot, data, current_spacing, new_spacing, is_seg, order, order_z, force_separate_z,
    separate_z_anisotropy_threshold, channel_axis, numeric_mode, device."""
    var where = _where("resample_to_spacing")
    var kind = 0
    var item = 0
    var x = _img_admit(args[1], "data", where, context, kind, item)
    var in_d = x.shape.copy()
    var rank = len(in_d)
    var ch = -1
    if args[9] is not None:
        ch = _img_int(args[9], "channel_axis", where, context)
        if ch < -rank or ch >= rank:
            raise Error("ValueError: " + where + ": channel_axis " + String(ch) + " is out of bounds for data of "
                        + String(rank) + " dimensions")
        if ch < 0:
            ch += rank
    var spatial = rank - (1 if ch >= 0 else 0)
    var cur = _img_reals(args[2], spatial, "current_spacing", where, context)
    var target = _img_reals(args[3], spatial, "new_spacing", where, context)
    for a in range(spatial):  # small-loop(the spatial axes)
        if not (cur[a] > Float64(0)) or not (target[a] > Float64(0)):
            raise Error("ValueError: " + where + ": spacings must be positive")
    var is_seg = _img_flag(args[4], "is_seg", where, context)
    var order = _img_int(args[5], "order", where, context)
    var order_z = _img_int(args[6], "order_z", where, context)
    # images and labels alike: orders 0..5 (labels of order 2..5: nnU-Net's per-label one-hot resample, the label
    # splines of image/resample_body.mojo; lane ref-gaps-2)
    if order < 0 or order > 5 or order_z < 0 or order_z > 5:
        raise Error("ValueError: " + where + ": order and order_z must be in 0..5, got " + String(order) + " and "
                    + String(order_z))
    var thr = _img_real(args[8], "separate_z_anisotropy_threshold", where, context)
    # the spatial axes of the data, in order
    var sp = List[Int]()
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if a != ch:
            sp.append(a)
    # nnU-Net compute_new_shape: int(round(old_spacing / new_spacing * old_shape))
    var out_d = in_d.copy()
    for k in range(spatial):  # small-loop(the spatial axes)
        var n = _img_round_half_even((cur[k] / target[k]) * Float64(in_d[sp[k]]))
        out_d[sp[k]] = n if n > 1 else 1
    # the separate-z rule
    var sep = False
    var axes = List[Int]()
    if args[7] is not None:
        sep = _img_flag(args[7], "force_separate_z", where, context)
        if sep:
            axes = _lowres_axes(cur)
    elif _anisotropic(cur, thr):
        sep = True
        axes = _lowres_axes(cur)
    elif _anisotropic(target, thr):
        sep = True
        axes = _lowres_axes(target)
    if sep and (len(axes) != 1 or spatial != 3):
        sep = False  # nnU-Net: two or three low-resolution axes resample together; a 2-D image has no z
    var y = _img_out(out_d, where, context)
    var same = True
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if in_d[a] != out_d[a]:
            same = False
    var zaxis = sp[axes[0]] if sep else -1
    var mid_d = in_d.copy()
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if a != ch and a != zaxis:
            mid_d[a] = out_d[a]
    var stages = 2 if (sep and in_d[zaxis] != out_d[zaxis]) else 1
    var ord1 = List[Int](length=IMG_MAX_RANK, fill=-1)
    var ord2 = List[Int](length=IMG_MAX_RANK, fill=-1)
    var stage1_out = mid_d.copy() if stages == 2 else out_d.copy()
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if a == ch or (same):
            continue
        if stages == 2 and a == zaxis:
            ord2[a] = order_z
        elif in_d[a] != stage1_out[a]:
            ord1[a] = order
    var ints = List[Int]()
    var provider = _img_provider(args, where, context)
    if is_seg:
        ints.append(rank)
        ints.append(stages)
        _img_dims_words(ints, in_d)
        _img_dims_words(ints, mid_d if stages == 2 else out_d)
        _img_dims_words(ints, out_d)
        for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(ord1[a])
        for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
            ints.append(ord2[a])
        _img_run(provider, IMG_OP_LABELS, [x.addr, y.addr], ints, List[Float64]())
        _ = x^
        return y.keep
    ints.append(rank)
    ints.append(IMG_MODE_NEAREST)  # skimage 'edge'
    ints.append(IMG_RULE_GRID)
    ints.append(1)
    ints.append(1)  # skimage resize's default clip
    ints.append(0)
    ints.append(IMG_FMODE_NEAREST)
    ints.append(stages)
    ints.append(IMG_MODE_NEAREST)  # map_coordinates(mode='nearest')
    # nnU-Net resizes each channel, and in the separate-z form each slice, with its own skimage call: one clip
    # range per channel and slice
    var gmask = 0
    if ch >= 0:
        gmask |= 1 << ch
    if sep:
        gmask |= 1 << zaxis
    ints.append(gmask)
    _img_dims_words(ints, in_d)
    _img_dims_words(ints, mid_d if stages == 2 else out_d)
    _img_dims_words(ints, out_d)
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(ord1[a])
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(ord2[a])
    var floats = List[Float64]()
    floats.append(Float64(0))
    floats.append(Float64(1))
    floats.append(Float64(0))
    for _ in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): anti_aliasing=False
        floats.append(Float64(0))
    _img_run(provider, IMG_OP_ZOOM, [x.addr, y.addr], ints, floats)
    _ = x^
    return y.keep


# ---------------------------------------------------------------------------------------------------- dispatch


def x_image_operation(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`operation` is an `IMG_DOOR_*` code; `args` the public function's arguments in its signature's order,
    after a leading None (slot 0, unused), its last two items `numeric_mode` and `device`."""
    classical_connect_numpy(context)
    if operation == IMG_DOOR_RESIZE:
        return _img_resize(args, context)
    if operation == IMG_DOOR_RESCALE:
        return _img_rescale(args, context)
    if operation == IMG_DOOR_ZOOM:
        return _img_zoom(args, context)
    if operation == IMG_DOOR_MAP_COORDINATES:
        return _img_map_coordinates(args, context)
    if operation == IMG_DOOR_SPLINE_FILTER:
        return _img_spline_filter(args, False, context)
    if operation == IMG_DOOR_SPLINE_FILTER1D:
        return _img_spline_filter(args, True, context)
    if operation == IMG_DOOR_RESAMPLE_TO_SPACING:
        return _img_resample_to_spacing(args, context)
    raise Error("RuntimeError: mojolearn.image: unknown operation " + String(operation))


def _python_error(error: Error) -> PyObjectPtr:
    """The Python exception of a refusal: its class from the message's prefix (bindings/x_fft_door.mojo's
    mapping), ValueError when it names none."""
    var message = String(error)
    if message.startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if message.startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    if message.startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if message.startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"),
                                      ExceptionType("PyExc_NotImplementedError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


def x_image_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_image_call(op, args, context)`: the public functions' one native call."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        if len(call) != 3:
            raise Error("TypeError: x_image_call takes (op, args, context)")
        var op = Int(py=call[0])
        var result = x_image_operation(op, call[1], call[2])
        return result.steal_data()
    except error:
        return _python_error(error)
