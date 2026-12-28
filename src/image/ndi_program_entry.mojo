# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ndimage's FUNCTIONS OF A CALLER'S FUNCTION (lane w864, 2026-12-25): SciPy 1.18.1's generic_filter, generic_filter1d,
vectorized_filter, generic_laplace (scipy/ndimage/_filters.py), geometric_transform (_interpolation.py) and
labeled_comprehension (_measurements.py), whose function is a mojolearn.optimize.UserObjective over a saved mojolearn.ops
program (core/schema/functions/ndimage_callables.json).

THE PROGRAM is evaluated by the optimizers' unit in 64-bit words (optimize/program_over.mojo), asked once a call through
optimize/seam_program_points.mojo. What is ndimage's stays here: the footprint, the axes and the origins (image/ndi_admit.mojo),
the boundary modes (image/resample_body.mojo `img_fold_filter`, the filters' one rule, read once for each place past an edge into
the window's table), map_coordinates' interpolation at the places a mapping answers (image/ndi_places.mojo), and the measurements'
order of the elements by label. On the GPU those places and the ordered elements stay in device memory between the two units.

The request's own ints (image/ndi_admit.mojo NDI_Q_OPTION): 0 the function's handle; then vectorized_filter 1 whether cval is
given; geometric_transform 1 the spline order, 2 prefilter, list 0 output_shape; labeled_comprehension 1 whether default is
given, 2 pass_positions, 3 out_dtype (0 None, else its dtype code + 1), list 0 the index. Its own floats: 2 the default, 3
batch_memory. Array 3: extra_arguments, float64.

The answers are float64 values written once in the answer's dtype (image/ndi_output.mojo `ndi_cast`): float64 for a float64
input, else float32; out_dtype's for labeled_comprehension. No host step over elements but those two casts, once a call. An
array that a session lends on the device is widened there by one launch, its answers cast by one, and neither crosses (lane
w912; `_over`, `_landed`)."""
from std.memory import bitcast

from core.device_lent import lent_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import (
    FN_C128, FN_F32, FN_F64, FN_I32, FN_I64, FN_U32, FN_U8, FnArray, FnResult, fn_numbers, fn_shape_text,
)
from core.fn_words import fn_given
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from image.host.ndi_measure_host import NdiMeasureHost
from image.image_plan import img_map_ints, img_scipy_mode_word
from image.ndi_admit import (
    NDI_A_OUTPUT, NDI_FORM_NONE, NDI_FORM_SEQUENCE, NDI_F_OPTION, NDI_LIST_FIRST, NDI_LIST_ORIGIN, NDI_MAX_ELEMENTS, NDI_Q_COUNT,
    NDI_Q_OPTION, NdiRequest, ndi_all_kept, ndi_check_origins, ndi_fmode, ndi_footprint, ndi_given_footprint, ndi_input,
    ndi_one_fmode, ndi_spread, ndi_window,
)
from image.ndi_lent import ImageArg, ImageFields, image_arg32, image_arg64, image_land64, image_words64
from image.ndi_measure_device import NdiMeasureDevice
from image.ndi_measure_entry import measure_plan
from image.ndi_measure_plan import NdiMeasureColumn
from image.ndi_output import ndi_cast, ndi_wide
from image.ndi_pairs import ndi_is_complex, ndi_parts, ndi_weave
from image.ndi_places import NdiRead, ndi_read_at
from image.ndi_program import NdiWindow
from image.resample_body import IMG_FMODE_NEAREST, IMG_MAX_RANK, IMG_MODE_REFLECT, img_fold_filter
from optimize.program_request import (
    PROGRAM_ARRAYS, PROGRAM_GROUPS, PROGRAM_LINES, PROGRAM_PLACES, PROGRAM_WINDOWS, PT_AXIS_WORDS, PT_EDGE, PT_HEAD,
    PT_OUTSIDE, ProgramRequest,
)
from optimize.seam_program_points import seam_program_over

# ---- the functions, from the table's first one on (image/ndi_entry.mojo)
comptime NDI_PROGRAM_FILTER = 0
comptime NDI_PROGRAM_FILTER1D = 1
comptime NDI_PROGRAM_VECTORIZED = 2
comptime NDI_PROGRAM_LAPLACE = 3
comptime NDI_PROGRAM_TRANSFORM = 4
comptime NDI_PROGRAM_COMPREHENSION = 5

comptime _HANDLE = 0
comptime _ARRAY_ARGS = 3
comptime _COMPLEX = "TypeError: Complex type not supported"


def _where(name: String) -> String:
    return "mojolearn.ndimage." + name


def _request(r: NdiRequest, what: Int, name: String, where: String, count: Int, units: Int) raises -> ProgramRequest:
    """A request for the function of the call, `name` its parameter, with extra_arguments' numbers."""
    var request = ProgramRequest(what, r.option(_HANDLE), name.copy(), where.copy(), count, units)
    var given = r.array(_ARRAY_ARGS)
    request.args = fn_numbers(given.address, given.count())
    return request^


def _over(mut request: ProgramRequest, x: FnArray, keeps: Bool) raises -> ImageArg:
    """The array `x` of a request, as float64 numbers: the caller's own words, or the request's; of an array lent on the device,
    device words, whose answers stay there when it `keeps` them. The caller names what comes back (`keep`) after the run."""
    if not on_device(x.dtype):
        if x.dtype == FN_F64:
            request.lent = x.address
        else:
            request.own = ndi_wide(x)
        return ImageArg(0, False)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var there = x.copy()
        var held = image_arg64(there)
        request.device.append(image_words64(held, x.count()))
        request.keeps = keeps
        return held^


def _stays(r: NdiRequest, x: FnArray) -> Bool:
    """Whether the call's answer stays on the device: its array was lent there, and no `output` in host memory was given."""
    return on_device(x.dtype) and r.a[unsafe_offset=NDI_A_OUTPUT] == 0


def _result(dtype: Int) -> FnResult:
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


def _like(x: FnArray) -> Int:
    """The dtype of an answer in the input's float dtype."""
    return FN_F64 if x.dtype & ~DEVICE_ARRAY_BIT == FN_F64 else FN_F32


def _answer(mut result: FnResult, shape: List[Int], values: List[Float64]) raises:
    """The field "out" of `shape` from as many float64 values."""
    var dtype = result.dtypes[0]
    var dst = result.alloc(0, shape)
    ndi_cast(FN_F64, Int(values.unsafe_ptr()), FnArray(dst, dtype, shape.copy()), len(values))
    _ = len(values)  # read through its address above


def _landed(var result: FnResult, shape: List[Int], request: ProgramRequest) raises -> Int:
    """The RESULT whose field "out" of `shape` is the answers of a request that ran, where they are."""
    if not request.keeps:
        _answer(result, shape, request.values)
        return result.mint()
    var fields = ImageFields(result^, True)
    image_land64(request.device[1], fields.alloc(0, shape), _count(shape), fields.fields.dtypes[0])
    return fields.mint()


def _count(dims: List[Int]) -> Int:
    var n = 1
    for a in range(len(dims)):  # small-loop(an array's axes)
        n *= dims[a]
    return n


def _strides(dims: List[Int]) -> List[Int]:
    var strides = List[Int](length=len(dims), fill=1)
    for a in range(len(dims) - 2, -1, -1):  # small-loop(the array's axes)
        strides[a] = strides[a + 1] * dims[a + 1]
    return strides^


def _table(units: List[Int], dims: List[Int], leads: List[Int], trails: List[Int], fmodes: List[Int], kept: Int,
           places: List[Int], cval: Float64) -> List[Int]:
    """The window's table (optimize/program_request.mojo): `units` windows along each axis, reaching `leads` places before an
    axis's first element and `trails` after its last, each continued by the axis's mode; a window keeps `kept` elements, whose
    places in it are `places`, one number an axis (none for a line)."""
    var rank = len(dims)
    var strides = _strides(dims)
    var t: List[Int] = [rank, kept, Int(bitcast[DType.int64](cval))]
    for a in range(rank):  # small-loop(the array's axes)
        t.append(units[a])
        t.append(dims[a])
        t.append(strides[a])
        t.append(leads[a])
        t.append(0)
    t.extend(Span(places))
    for a in range(rank):  # small-loop(the array's axes)
        t[PT_HEAD + a * PT_AXIS_WORDS + PT_EDGE] = len(t)
        for j in range(leads[a] + trails[a]):  # driver-loop: over a window's length (a parameter, not data)
            var at = img_fold_filter(j - leads[a] if j < leads[a] else dims[a] + j - leads[a], dims[a], fmodes[a])
            t.append(PT_OUTSIDE if at < 0 else at * strides[a])
    return t^


def _window_places(w: NdiWindow) -> List[Int]:
    """Each kept element's place in the window, one number an axis."""
    var rank = len(w.lengths)
    var steps = _strides(w.lengths)
    var places = List[Int](capacity=rank * len(w.kept))
    for k in range(len(w.kept)):  # driver-loop: over the window's elements (a parameter, not data)
        var rest = w.kept[k]
        for a in range(rank):  # small-loop(the array's axes)
            places.append(rest // steps[a])
            rest = rest % steps[a]
    return places^


# ---------------------------------------------------------------------------------------------------- windows


def _generic_filter(r: NdiRequest) raises -> Int:
    var where = _where("generic_filter")
    var x = ndi_input(r, where)
    if ndi_is_complex(x):
        raise Error(String(_COMPLEX))
    var rank = x.rank()
    var axes = r.axes(rank)
    var n = len(axes)
    var result = _result(_like(x))
    var element = ndi_footprint(r, n, result, "RuntimeError: no footprint or filter size provided")
    var origins = r.ints(NDI_LIST_ORIGIN, n)
    ndi_check_origins(element.lengths, origins, "invalid origin")
    var fmode = ndi_one_fmode(r.mode_text(), "boundary mode not supported")
    if x.count() == 0:
        _ = result.alloc(0, x.dims)
        return result.mint()
    var w = ndi_window(element.lengths, element.kept, 0, Float32(1), axes, rank, False)
    var spread = ndi_spread(origins, axes, rank, 0)
    var values = _over_windows(r, where, x, x.dims, w, spread, List[Int](length=rank, fill=fmode), r.cval(), True, 0)
    return _landed(result^, x.dims, values)


def _over_windows(r: NdiRequest, where: String, x: FnArray, units: List[Int], w: NdiWindow, origins: List[Int],
                  fmodes: List[Int], cval: Float64, one: Bool, most: Int, valid: Bool = False) raises -> ProgramRequest:
    """The function of the call over the window `w` at each of `units` places; `valid`: every window lies on the array."""
    var leads = List[Int]()
    var trails = List[Int]()
    for a in range(x.rank()):  # small-loop(the array's axes)
        var lead = 0 if valid else w.lengths[a] // 2 + origins[a]
        leads.append(lead)
        trails.append(0 if valid else w.lengths[a] - 1 - lead)
    var request = _request(r, PROGRAM_WINDOWS, "function", where, x.count(), _count(units))
    var held = _over(request, x, _stays(r, x))
    request.table = _table(units, x.dims, leads, trails, fmodes, len(w.kept), _window_places(w), cval)
    request.one = one
    request.most = most
    seam_program_over(request)
    held.keep()
    return request^


def _vectorized_filter(r: NdiRequest) raises -> Int:
    """The program of one window stands for scipy's function of all of them with axis=; its answers, when there are several, are
    the last axis of the answer."""
    var where = _where("vectorized_filter")
    var x = ndi_input(r, where)
    if ndi_is_complex(x):
        raise Error("TypeError: " + where + ": input is complex; a saved program takes real numbers")
    var footprint = r.array(1)
    var sized = r.form(NDI_LIST_FIRST) != NDI_FORM_NONE
    if not sized and not footprint.given():
        raise Error("ValueError: Either `size` or `footprint` must be provided.")
    if sized and footprint.given():
        raise Error("ValueError: Either `size` or `footprint` may be provided, not both.")
    var rank = x.rank()
    var axes = r.axes(rank)
    var n = len(axes)
    var given = r.q[unsafe_offset=NDI_Q_COUNT + NDI_LIST_FIRST] if r.form(NDI_LIST_FIRST) == NDI_FORM_SEQUENCE else n
    if footprint.given():
        given = footprint.rank()
    if given != n:
        raise Error("ValueError: `axes` must be compatible with the dimensionality of the window specified by `size` or "
                    + "`footprint`.")
    var lengths: List[Int]
    var kept: List[Bool]
    if sized:
        lengths = r.ints(NDI_LIST_FIRST, n)
        for k in range(n):  # small-loop(the axes)
            if lengths[k] < 1:
                raise Error("ValueError: All elements of `size` must be positive integers.")
        kept = ndi_all_kept(lengths)
    else:
        var element = ndi_given_footprint(footprint)
        lengths = element.lengths.copy()
        kept = element.kept.copy()
    if r.form(NDI_LIST_ORIGIN) == NDI_FORM_SEQUENCE and r.q[unsafe_offset=NDI_Q_COUNT + NDI_LIST_ORIGIN] != n:
        raise Error("ValueError: `origin` must be an integer or tuple of integers with length equal to the number of axes.")
    var origins = r.ints(NDI_LIST_ORIGIN, n)
    var mode = r.mode_text()
    var valid = mode == "valid"
    if not valid and (len(mode.split("\x1f")) != 1 or img_scipy_mode_word(mode) < 0):
        raise Error("ValueError: `mode` must be one of 'reflect', 'constant', 'nearest', 'mirror', 'wrap', 'grid-mirror', "
                    + "'grid-constant', 'grid-wrap' and 'valid'.")
    if valid:
        for k in range(n):  # small-loop(the axes)
            if origins[k] != 0:
                raise Error("ValueError: `mode='valid'` is incompatible with use of `origin`.")
    if fn_given(r.q, NDI_Q_OPTION + 1) and mode != "constant" and mode != "grid-constant":
        raise Error("ValueError: Use of `cval` is compatible only with `mode='constant'`.")
    var batch = r.f[unsafe_offset=NDI_F_OPTION + 1]
    if not (batch > Float64(0)):
        raise Error("ValueError: `batch_memory` must be positive number.")
    ndi_check_origins(lengths, origins, "`origin` must leave each element inside its window.")
    var result = _result(_like(x))
    var units = x.dims.copy()
    if x.count() == 0:
        _ = result.alloc(0, units)
        return result.mint()
    if valid:
        for k in range(n):  # small-loop(the axes)
            units[axes[k]] -= lengths[k] - 1
            if units[axes[k]] < 1:
                raise Error("ValueError: window shape cannot be larger than input array shape")
    var w = ndi_window(lengths, kept, 0, Float32(1), axes, rank, False)
    # batch_memory: the bytes of the windows (float64 words) held at once
    var bytes = 8 * max(len(w.kept), 1)
    var most = 0
    if batch < Float64(bytes) * Float64(_count(units)):
        most = Int(batch) // bytes
        if most < 1:
            raise Error("ValueError: `batch_memory` is insufficient for minimum chunk size.")
    var fmode = IMG_FMODE_NEAREST if valid else ndi_fmode(mode)  # (a valid window reads nothing past an edge)
    var ran = _over_windows(r, where, x, units, w, ndi_spread(origins, axes, rank, 0), List[Int](length=rank, fill=fmode),
                            r.cval(), False, most, valid)
    if ran.outputs != 1:
        units.append(ran.outputs)
    return _landed(result^, units, ran)


# ---------------------------------------------------------------------------------------------------- lines and whole arrays


def _generic_filter1d(r: NdiRequest) raises -> Int:
    """The program of a line continued by filter_size - 1 elements, which answers the line."""
    var where = _where("generic_filter1d")
    var x = ndi_input(r, where)
    if ndi_is_complex(x):
        raise Error(String(_COMPLEX))
    var size = r.ints(NDI_LIST_FIRST, 1)[0]
    if size < 1:
        raise Error("RuntimeError: invalid filter size")
    var rank = x.rank()
    var axis = r.axis(rank, where)
    var lead = size // 2 + r.ints(NDI_LIST_ORIGIN, 1)[0]
    if lead < 0 or lead >= size:
        raise Error("ValueError: invalid origin")
    var fmode = ndi_one_fmode(r.mode_text(), "boundary mode not supported")
    var result = _result(_like(x))
    if x.count() == 0:
        _ = result.alloc(0, x.dims)
        return result.mint()
    var units = x.dims.copy()
    units[axis] = 1
    var leads = List[Int](length=rank, fill=0)
    var trails = List[Int](length=rank, fill=0)
    leads[axis] = lead
    trails[axis] = size - 1 - lead
    var request = _request(r, PROGRAM_LINES, "function", where, x.count(), _count(units))
    var held = _over(request, x, _stays(r, x))
    request.table = _table(units, x.dims, leads, trails, List[Int](length=rank, fill=fmode), x.dims[axis] + size - 1,
                           List[Int](), r.cval())
    request.axes = List[Int](length=1, fill=axis)
    request.step = _strides(x.dims)[axis]
    seam_program_over(request)
    held.keep()
    return _landed(result^, x.dims, request)


def _generic_laplace(r: NdiRequest) raises -> Int:
    """The sum over the axes of the program of the array and an axis."""
    var where = _where("generic_laplace")
    var x = ndi_input(r, where)
    if ndi_is_complex(x):
        raise Error("TypeError: " + where + ": input is complex; a saved program takes real numbers")
    var axes = r.axes(x.rank())
    var text = r.mode_text()
    var names = text.split("\x1f")
    if len(names) != 1 and len(names) != len(axes):
        raise Error("RuntimeError: sequence argument must have length equal to input rank")
    var modes = List[Int]()
    var stated = r.cval() != Float64(0)
    for k in range(len(axes)):  # small-loop(the axes)
        var word = img_scipy_mode_word(String(names[k if len(names) > 1 else 0]))
        if word < 0:
            raise Error("RuntimeError: boundary mode not supported")
        stated = stated or word != IMG_MODE_REFLECT
        modes.append(word)
    var result = _result(_like(x))
    if len(axes) == 0 or x.count() == 0:  # (no axis: scipy answers the input)
        if on_device(x.dtype) and x.count() > 0:
            var n = x.count()
            var stays = _stays(r, x)
            var same = image_arg64(x)
            if not stays:
                _answer(result, x.dims, lent_home[DType.float64](same.address, n))
                same.keep()
                return result.mint()
            var fields = ImageFields(result^, True)
            image_land64(image_words64(same, n), fields.alloc(0, x.dims), n, fields.fields.dtypes[0])
            same.keep()
            return fields.mint()
        var dtype = result.dtypes[0]
        ndi_cast(x.dtype, x.address, FnArray(result.alloc(0, x.dims), dtype, x.dims.copy()), x.count())
        return result.mint()
    var request = _request(r, PROGRAM_ARRAYS, "derivative2", where, x.count(), 1)
    var held = _over(request, x, _stays(r, x))
    request.axes = axes^
    request.modes = modes^
    request.constant = r.cval()
    request.stated = stated
    seam_program_over(request)
    held.keep()
    return _landed(result^, x.dims, request)


# ---------------------------------------------------------------------------------------------------- a mapping


def _geometric_transform[DEVICE: Bool](r: NdiRequest) raises -> Int:
    var where = _where("geometric_transform")
    var order = r.option(1)
    if order < 0 or order > 5:
        raise Error("RuntimeError: spline order not supported")
    var x = ndi_input(r, where)
    var rank = x.rank()
    if rank > IMG_MAX_RANK:
        raise Error("ValueError: " + where + ": input must have at most " + String(IMG_MAX_RANK) + " dimensions, got "
                    + String(rank))
    if x.count() == 0:
        raise Error("ValueError: " + where + ": input is empty, shape " + fn_shape_text(x.dims))
    var shape = x.dims.copy()
    if r.form(NDI_LIST_FIRST) != NDI_FORM_NONE:
        shape = r.ints(NDI_LIST_FIRST, r.q[unsafe_offset=NDI_Q_COUNT + NDI_LIST_FIRST])
    if len(shape) < 1:
        raise Error("RuntimeError: input and output rank must be > 0")
    if len(shape) > 8:
        raise Error("ValueError: " + where + ": output_shape must have at most 8 dimensions, got " + String(len(shape)))
    var n = 1
    for a in range(len(shape)):  # small-loop(the answer's axes)
        if shape[a] < 0:
            raise Error("ValueError: negative dimensions are not allowed")
        if shape[a] > 0 and n > NDI_MAX_ELEMENTS // shape[a]:
            raise Error("ValueError: " + where + ": the output would have more than " + String(NDI_MAX_ELEMENTS)
                        + " elements")
        n *= shape[a]
    var mode = img_scipy_mode_word(r.mode_text())
    if mode < 0:
        raise Error("RuntimeError: boundary mode not supported")
    var pairs = ndi_is_complex(x)
    # lane w912: the answer of an array lent on the device stays there
    var result = ImageFields(_result(x.dtype if pairs else FN_F32), on_device(x.dtype) and r.a[unsafe_offset=NDI_A_OUTPUT] == 0)
    var dst = result.alloc(0, shape)
    if n > 0:
        var request = _request(r, PROGRAM_PLACES, "mapping", where, 0, n)
        request.table = shape.copy()
        request.wanted = rank
        var ints = img_map_ints(x.dims, n, order, mode, r.option(2) != 0)
        if pairs:
            # scipy: the real and the imaginary part at the same places, cval belonging to the real one
            var parts = ndi_parts[DEVICE](x)
            var re = List[Float32](unsafe_uninit_length=n)
            var im = List[Float32](unsafe_uninit_length=n)
            ndi_read_at[DEVICE](request, [NdiRead(parts.address(0), r.cval(), Int(re.unsafe_ptr())),
                                          NdiRead(parts.address(1), Float64(0), Int(im.unsafe_ptr()))], ints)
            ndi_weave[DEVICE](re, im, n, x.dtype == FN_C128, dst)
            _ = len(parts.re) + len(parts.im)  # read through their addresses above
        else:
            var xf = image_arg32(x)
            ndi_read_at[DEVICE](request, [NdiRead(xf.address, r.cval(), dst)], ints, xf.there, result.there())
            xf.keep()  # read through its address above
    if x.dtype == FN_F64:
        result.fields.widen(0)
    return result.mint()


# ---------------------------------------------------------------------------------------------------- labels


def _integers_hold(answers: List[Float64], dtype: Int, where: String) raises:
    """Refuse an answer that `dtype`, an integer type, does not hold once its fraction is dropped (toward zero, as NumPy's
    assignment drops it). scipy assigns func's float64 to the array, and C leaves that conversion undefined for a NaN, a value
    past the type's ends and a negative one into an unsigned type: NumPy's word then depends on the machine."""
    # the open interval of the numbers whose whole part the type holds (int64's lower end is its own: -2^63 - 1 is no float64)
    var low = Float64(-1)
    var high = Float64(256)
    if dtype == FN_U32:
        high = Float64(4294967296)
    elif dtype == FN_I32:
        low = Float64(-2147483649)
        high = Float64(2147483648)
    elif dtype == FN_I64:
        low = Float64(-9223372036854777856.0)  # the float64 before -2^63
        high = Float64(9223372036854775808.0)
    for j in range(len(answers)):  # driver-loop: over the labels asked for (a parameter, not data)
        if not (answers[j] > low and answers[j] < high):
            var name = "uint8" if dtype == FN_U8 else ("uint32" if dtype == FN_U32 else (
                "int32" if dtype == FN_I32 else "int64"))
            raise Error("ValueError: " + where + ": the answer " + String(answers[j]) + " does not fit out_dtype " + name)


def _comprehension[C: NdiMeasureColumn](r: NdiRequest) raises -> Int:
    """The program of each label's elements, in the order of their positions."""
    var where = _where("labeled_comprehension")
    var shape = List[Int]()
    var held = List[ImageArg]()
    var plan = measure_plan(r, shape, held, where, comprehension=True)
    var asked = r.form(NDI_LIST_FIRST) != NDI_FORM_NONE  # else scipy answers func of the one group, whatever it holds
    var dtype = FN_F64 if r.option(3) == 0 else r.option(3) - 1
    if dtype != FN_F64 and dtype != FN_F32 and dtype != FN_I32 and dtype != FN_I64 and dtype != FN_U8 and dtype != FN_U32:
        raise Error("TypeError: " + where + ": out_dtype must be one of float64, float32, int64, int32, uint32, uint8")
    var fill = r.f[unsafe_offset=NDI_F_OPTION]
    if not fn_given(r.q, NDI_Q_OPTION + 1):
        # NumPy writes None into a float array as NaN and into an integer one not at all
        if asked and dtype != FN_F64 and dtype != FN_F32:
            raise Error("TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'")
        fill = bitcast[DType.float64](UInt64(0x7FF8000000000000))
    var request = ProgramRequest(PROGRAM_GROUPS, r.option(_HANDLE), "func", where.copy(), 0, plan.groups())
    request.passed = r.option(2) != 0
    request.whole = not asked
    if plan.n > 0 and len(plan.wanted) > 0:
        var column = C(plan, False)
        column.ordered(request)  # (its last read-back waited for every launch over the arrays' words)
    else:
        request.first = List[Int](length=plan.groups(), fill=0)
        request.counts = List[Int](length=plan.groups(), fill=0)
    _ = len(held)  # the arrays' words, read through their addresses above
    seam_program_over(request)
    var answers = List[Float64](capacity=len(plan.wanted))
    for j in range(len(plan.wanted)):  # driver-loop: over the labels asked for (a parameter, not data)
        var g = Int(plan.wanted[j])
        answers.append(request.values[g] if request.counts[g] > 0 or not asked else fill)
    if dtype != FN_F64 and dtype != FN_F32:
        _integers_hold(answers, dtype, where)
    var result = _result(dtype)
    _answer(result, shape, answers)
    return result.mint()


def ndi_program_call[DEVICE: Bool](r: NdiRequest, which: Int) raises -> Int:
    """One of the functions above (NDI_PROGRAM_FILTER ..) on the library's column."""
    if which == NDI_PROGRAM_FILTER:
        return _generic_filter(r)
    if which == NDI_PROGRAM_FILTER1D:
        return _generic_filter1d(r)
    if which == NDI_PROGRAM_VECTORIZED:
        return _vectorized_filter(r)
    if which == NDI_PROGRAM_LAPLACE:
        return _generic_laplace(r)
    if which == NDI_PROGRAM_TRANSFORM:
        return _geometric_transform[DEVICE](r)
    comptime if DEVICE:
        return _comprehension[NdiMeasureDevice](r)
    else:
        return _comprehension[NdiMeasureHost](r)
