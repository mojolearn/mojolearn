# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FUNCTION ENTRY OF ndimage (lane w753, 2026-12-23): SciPy 1.18.1's scipy.ndimage
(core/schema/functions/ndimage*.json), routed by image/function_rows_image.mojo to the instance of the library's column:
`ndimage_fn_entry_v1[False]` the host's (image/host/ndi_*.mojo), `[True]` a GPU's (image/ndi_*device.mojo). The linear,
rank and grey morphology filters are formed here into a program of passes (image/ndi_program.mojo) that both columns
run; the other functions have an entry file each: the Fourier filters, shift and rotate (ndi_move_entry.mojo), the
binary morphology (ndi_binary_entry.mojo), the distance transforms (ndi_distance_entry.mojo), the measurements
(ndi_measure_entry.mojo), find_objects, value_indices and watershed_ift (ndi_objects_entry.mojo), the functions of a
caller's function (ndi_program_entry.mojo). zoom, map_coordinates
and the spline filters are image/fn_entry.mojo's; affine_transform, label and binary_fill_holes medimg/fn_entry.mojo's.

THE REQUEST (descriptor; every word borrowed until return; image/ndi_admit.mojo names them):
  addresses (12): 0 the input as given, 1 weights / footprint, 2 structure, 3 a fourth array, 4 .. 8 the five lists
    (float64 words): 4 sigma / size, 5 origin, 6 axes, 7 order, 8 radius; 9 mode's text (a sequence of names joined by the
    unit separator); 10 the caller's `output` (a distance transform's `distances`), 11 its `indices`: written in place
    (image/ndi_output.mojo; 0: not given)
  ints (84): 64 .. 73 and 74 .. 83 the last two's rank, lengths and dtype; before them each array k's rank, eight
    lengths and dtype at 10 k .. 10 k + 9; the lists' counts 40 .. 44, their forms
    45 .. 49 (0 None, 1 a number, 2 a sequence) and int scalars 50 .. 54; 55 mode's byte count; 56 axis; 57 .. 63 the
    function's own: 57 order (gaussian_filter1d) / rank / the derivative word, 58 radius (gaussian_filter1d; its
    absent-value flag 59); the Fourier filters, shift and rotate: image/ndi_move_entry.mojo
  floats (4): 0 cval, 1 list 0's number, 2 truncate / percentile
THE RESULT WORD: the RESULT the entry mints, its field "out" (float32, float64 for a float64 input: the float32 words
widened; complex64 or complex128 for a complex input or complex weights: `_filter_pairs`, image/ndi_pairs.mojo).

Cost per call: the request's few words, one program, one operation of the column, one output allocation."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import LentAnswers, device_answer_end
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import (
    FN_C128, FN_C64, FN_F32, FN_F64, FnArray, FnF32, FnIntPtr, FnResult, fn_array, fn_as_f32, fn_result_widen_f64, fn_shape_text,
)
from core.fn_words import fn_given
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.session_queue import IMAGE_CTX_SLOT
from image.host.ndi_host import ndi_run_host
from image.image_plan import IMG_GAUSS_MAX_RADIUS
from checks.numerics import identical_mul64
from image.ndi_admit import (
    NDI_A_OUTPUT, NDI_FORM_NONE, NDI_F_OPTION, NDI_F_SCALAR,
    NDI_LIST_FIRST, NDI_LIST_ORDER, NDI_LIST_ORIGIN, NDI_LIST_RADIUS, NDI_Q_ARRAY, NDI_Q_OPTION, NDI_SIZE_IGNORED, NdiRequest, ndi_all_kept,
    ndi_check_origins, ndi_fmode, ndi_fmodes, ndi_footprint, ndi_input, ndi_kept, ndi_mirrored_origins, ndi_one_fmode, ndi_spread,
    ndi_window,
)
from image.ndi_binary_entry import (
    ndi_generate_structure_call, ndi_hit_or_miss_call, ndi_iterate_structure_call, ndi_morphology_call,
)
from image.ndi_body import (
    NDI_BLEND_ADD, NDI_BLEND_ADD_SQUARE, NDI_BLEND_COPY, NDI_BLEND_FROM, NDI_BLEND_LESS, NDI_BLEND_ROOT,
    NDI_BLEND_SQUARE, NDI_LINE_MAX, NDI_LINE_MEAN, NDI_LINE_MIN, NDI_WINDOW_GIVEN, NDI_WINDOW_MAX, NDI_WINDOW_MIN,
    NDI_WINDOW_SUM,
)
from image.ndi_device import ndi_run_device
from image.ndi_distance import NDI_EUCLIDEAN
from image.ndi_distance_entry import ndi_chamfer_metric, ndi_distance_call
from image.ndi_fourier import NDI_FOURIER_DISC, NDI_FOURIER_GAUSSIAN, NDI_FOURIER_SHIFT, NDI_FOURIER_UNIFORM
from image.ndi_measure_entry import ndi_measure_call
from image.ndi_move_entry import ndi_fourier_call, ndi_move_call
from image.ndi_objects_entry import ndi_find_objects_call, ndi_value_indices_call, ndi_watershed_call
from image.ndi_output import ndi_landed
from image.ndi_pairs import (
    NP_ADD, NP_APART, NP_LESS, NP_ROOT, NP_SQUARES, NP_WEAVE, NP_WEAVE_WIDE, NdiOwnRequest, NdiParts, NdiTaps, ndi_is_complex,
    ndi_parts, ndi_weave, ndi_weights, ndi_words_there, np_run, np_there,
)
from image.ndi_program import NdiProgram, NdiWindow
from image.ndi_program_entry import ndi_program_call

comptime NDIMAGE_FN_ABI = "mojolearn.ndimage.functions.v1"
comptime NDIMAGE_FN_CORRELATE1D = 0
comptime NDIMAGE_FN_CONVOLVE1D = 1
comptime NDIMAGE_FN_CORRELATE = 2
comptime NDIMAGE_FN_CONVOLVE = 3
comptime NDIMAGE_FN_GAUSSIAN_FILTER1D = 4
comptime NDIMAGE_FN_GAUSSIAN_FILTER = 5
comptime NDIMAGE_FN_UNIFORM_FILTER1D = 6
comptime NDIMAGE_FN_UNIFORM_FILTER = 7
comptime NDIMAGE_FN_PREWITT = 8
comptime NDIMAGE_FN_SOBEL = 9
comptime NDIMAGE_FN_LAPLACE = 10
comptime NDIMAGE_FN_GAUSSIAN_LAPLACE = 11
comptime NDIMAGE_FN_GENERIC_GRADIENT_MAGNITUDE = 12
comptime NDIMAGE_FN_GAUSSIAN_GRADIENT_MAGNITUDE = 13
comptime NDIMAGE_FN_MINIMUM_FILTER1D = 14
comptime NDIMAGE_FN_MAXIMUM_FILTER1D = 15
comptime NDIMAGE_FN_MINIMUM_FILTER = 16
comptime NDIMAGE_FN_MAXIMUM_FILTER = 17
comptime NDIMAGE_FN_RANK_FILTER = 18
comptime NDIMAGE_FN_MEDIAN_FILTER = 19
comptime NDIMAGE_FN_PERCENTILE_FILTER = 20
comptime NDIMAGE_FN_GREY_EROSION = 21
comptime NDIMAGE_FN_GREY_DILATION = 22
comptime NDIMAGE_FN_GREY_OPENING = 23
comptime NDIMAGE_FN_GREY_CLOSING = 24
comptime NDIMAGE_FN_MORPHOLOGICAL_GRADIENT = 25
comptime NDIMAGE_FN_MORPHOLOGICAL_LAPLACE = 26
comptime NDIMAGE_FN_WHITE_TOPHAT = 27
comptime NDIMAGE_FN_BLACK_TOPHAT = 28
comptime NDIMAGE_FN_FOURIER_GAUSSIAN = 29
comptime NDIMAGE_FN_FOURIER_UNIFORM = 30
comptime NDIMAGE_FN_FOURIER_ELLIPSOID = 31
comptime NDIMAGE_FN_FOURIER_SHIFT = 32
comptime NDIMAGE_FN_SHIFT = 33
comptime NDIMAGE_FN_ROTATE = 34
comptime NDIMAGE_FN_BINARY_EROSION = 35
comptime NDIMAGE_FN_BINARY_DILATION = 36
comptime NDIMAGE_FN_BINARY_OPENING = 37
comptime NDIMAGE_FN_BINARY_CLOSING = 38
comptime NDIMAGE_FN_BINARY_HIT_OR_MISS = 39
comptime NDIMAGE_FN_BINARY_PROPAGATION = 40
comptime NDIMAGE_FN_GENERATE_BINARY_STRUCTURE = 41
comptime NDIMAGE_FN_ITERATE_STRUCTURE = 42
comptime NDIMAGE_FN_DISTANCE_TRANSFORM_EDT = 43
comptime NDIMAGE_FN_DISTANCE_TRANSFORM_CDT = 44
comptime NDIMAGE_FN_DISTANCE_TRANSFORM_BF = 45
comptime NDIMAGE_FN_MEASURE = 46  # 46 + NDI_MEASURE_SUM .. NDI_MEASURE_HISTOGRAM (image/ndi_measure_entry.mojo)
comptime NDIMAGE_FN_FIND_OBJECTS = 58
comptime NDIMAGE_FN_VALUE_INDICES = 59
comptime NDIMAGE_FN_WATERSHED_IFT = 60
comptime NDIMAGE_FN_PROGRAM = 61  # 61 + NDI_PROGRAM_FILTER .. NDI_PROGRAM_COMPREHENSION (image/ndi_program_entry.mojo)
comptime NDIMAGE_FN_OPERATION_COUNT = 67
comptime NDIMAGE_FN_OPERATIONS = "0 correlate1d -;1 convolve1d -;2 correlate -;3 convolve -;4 gaussian_filter1d -;5 gaussian_filter -;6 uniform_filter1d -;7 uniform_filter -;8 prewitt -;9 sobel -;10 laplace -;11 gaussian_laplace -;12 generic_gradient_magnitude -;13 gaussian_gradient_magnitude -;14 minimum_filter1d -;15 maximum_filter1d -;16 minimum_filter -;17 maximum_filter -;18 rank_filter -;19 median_filter -;20 percentile_filter -;21 grey_erosion -;22 grey_dilation -;23 grey_opening -;24 grey_closing -;25 morphological_gradient -;26 morphological_laplace -;27 white_tophat -;28 black_tophat -;29 fourier_gaussian -;30 fourier_uniform -;31 fourier_ellipsoid -;32 fourier_shift -;33 shift -;34 rotate -;35 binary_erosion -;36 binary_dilation -;37 binary_opening -;38 binary_closing -;39 binary_hit_or_miss -;40 binary_propagation -;41 generate_binary_structure -;42 iterate_structure -;43 distance_transform_edt -;44 distance_transform_cdt -;45 distance_transform_bf -;46 sum_labels -;47 mean -;48 variance -;49 standard_deviation -;50 minimum -;51 maximum -;52 extrema -;53 minimum_position -;54 maximum_position -;55 median -;56 center_of_mass -;57 histogram -;58 find_objects -;59 value_indices -;60 watershed_ift -;61 generic_filter -;62 generic_filter1d -;63 vectorized_filter -;64 generic_laplace -;65 geometric_transform -;66 labeled_comprehension -"
comptime NDIMAGE_FN_ADDRESSES = 12
comptime NDIMAGE_FN_INTS = 84
comptime _A_OUTPUT = NDI_A_OUTPUT
comptime _A_INDICES = NDI_A_OUTPUT + 1
comptime _Q_OUTPUT = 64
comptime _Q_INDICES = 74
comptime NDIMAGE_FN_FLOATS = 4

#: scipy skips a Gaussian of this standard deviation or less.
comptime _SIGMA_NONE = Float64(1e-15)
#: scipy drops weights of this size or less from a correlation (DBL_EPSILON).
comptime _WEIGHT_NONE = Float64(2.220446049250313e-16)
#: the weights of a call lie in host memory
comptime _HERE = -1


def _where(name: String) -> String:
    return "mojolearn.ndimage." + name


@always_inline
def _next(cur: Int, first: Int, second: Int) -> Int:
    """The buffer a chain of passes writes after reading `cur`: `first`, then in turn."""
    return second if cur == first else first


# ---------------------------------------------------------------------------------------------------- linear filters


def _weights(w: FnArray) raises -> List[Float32]:
    if w.rank() != 1 or w.count() < 1:
        raise Error("RuntimeError: no filter weights given")
    var held = fn_as_f32(w)
    var found = List[Float32](capacity=w.count())
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=held.address)
    for k in range(w.count()):  # driver-loop: over the filter's taps (a parameter, not data)
        found.append(src[unsafe_offset=k])
    _ = len(held.held)
    return found^


def _correlate1d(r: NdiRequest, mut p: NdiProgram, convolve: Bool, where: String, there: Int = _HERE) raises:
    """`there`: the kind of the pass of weights that lie on the device (image/ndi_pairs.mojo `NdiTaps`), else `_HERE`."""
    var weights = List[Float32]()
    if there == _HERE:
        weights = _weights(r.array(1))
    var axis = r.axis(len(p.dims), where)
    var origins = r.ints(NDI_LIST_ORIGIN, 1)
    var lengths: List[Int] = [r.array(1).count()]
    if convolve:
        origins = ndi_mirrored_origins(lengths, origins)
        weights.reverse()
    ndi_check_origins(lengths, origins, "Invalid origin; origin must satisfy -(len(weights) // 2) <= origin <= "
                      + "(len(weights)-1) // 2")
    if there != _HERE:
        p.line(there, 0, 1, axis, lengths[0], origins[0], ndi_fmode(r.mode_text()))
        return
    p.weighted_line(0, 1, axis, weights, origins[0], ndi_fmode(r.mode_text()))


def _refuse_weights_rank(rank: Int, axes: Int) raises:
    raise Error("RuntimeError: weights.ndim (" + String(rank) + ") must match len(axes) (" + String(axes) + ")")


def _correlate(r: NdiRequest, mut p: NdiProgram, convolve: Bool, there: Int = _HERE) raises:
    var rank = len(p.dims)
    var axes = r.axes(rank)
    var given = r.array(1)
    if given.rank() != len(axes) or given.count() == 0:
        _refuse_weights_rank(given.rank(), len(axes))
    var origins = r.ints(NDI_LIST_ORIGIN, len(axes))
    if convolve:
        origins = ndi_mirrored_origins(given.dims, origins)
    ndi_check_origins(given.dims, origins, "Invalid origin; origin must satisfy -(weights.shape[k] // 2) <= origin[k] "
                      + "<= (weights.shape[k]-1) // 2")
    var fmode = ndi_one_fmode(r.mode_text(), "A sequence of modes is not supported")
    if there != _HERE:  # every place of the window: the pass itself passes over the weights that do not count
        p.window(NDI_WINDOW_GIVEN, 0, 1, ndi_window(given.dims, ndi_all_kept(given.dims), 0, Float32(1), axes, rank, convolve),
                 ndi_spread(origins, axes, rank, 0), fmode)
        return
    var held = fn_as_f32(given)
    var kept = ndi_all_kept(given.dims)
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=held.address)
    var some = False
    for k in range(len(kept)):  # driver-loop: over the weights (a parameter, not data)
        kept[k] = not (abs(Float64(src[unsafe_offset=k])) <= _WEIGHT_NONE)
        if kept[k]:
            some = True
    if not some:
        kept[0] = True  # weights that are all 0: one of them, so every element is 0
    var w = ndi_window(given.dims, kept, held.address, Float32(1), axes, rank, convolve)
    _ = len(held.held)
    p.window(NDI_WINDOW_SUM, 0, 1, w, ndi_spread(origins, axes, rank, 0), fmode)


def _gauss_radius(sigma: Float64, truncate: Float64) raises -> Int:
    """scipy's int(truncate * sigma + 0.5)."""
    var wide = identical_mul64(truncate, sigma) + Float64(0.5)
    if not (wide < Float64(IMG_GAUSS_MAX_RADIUS + 1)):
        raise Error("ValueError: a Gaussian of sigma " + String(sigma) + " and truncate " + String(truncate)
                    + " has a radius above " + String(IMG_GAUSS_MAX_RADIUS))
    return Int(wide)


def _gauss_check(order: Int, radius: Int) raises:
    if order < 0:
        raise Error("ValueError: order must be non-negative")
    if radius < 0:
        raise Error("ValueError: Radius must be a nonnegative integer.")
    if radius > IMG_GAUSS_MAX_RADIUS:
        raise Error("ValueError: Radius must be at most " + String(IMG_GAUSS_MAX_RADIUS))


@fieldwise_init
struct _Gauss(Copyable, Movable):
    """A Gaussian filter's words for each filtered axis (its radius -1: truncate's)."""
    var axes: List[Int]
    var sigmas: List[Float64]
    var radii: List[Int]
    var fmodes: List[Int]
    var truncate: Float64

    def line(self, mut p: NdiProgram, src: Int, dst: Int, k: Int, order: Int, fmode: Int) raises:
        var radius = self.radii[k] if self.radii[k] != -1 else _gauss_radius(self.sigmas[k], self.truncate)
        _gauss_check(order, radius)
        p.gaussian_line(src, dst, self.axes[k], self.sigmas[k], order, radius, fmode)


def _gauss(r: NdiRequest, rank: Int) raises -> _Gauss:
    """gaussian_filter's axes, sigma, radius and modes."""
    var axes = r.axes(rank)
    var n = len(axes)
    var sigmas = r.reals(NDI_LIST_FIRST, r.f[unsafe_offset=NDI_F_SCALAR], n)
    var radii = List[Int](length=n, fill=-1)
    if r.form(NDI_LIST_RADIUS) != NDI_FORM_NONE:
        radii = r.ints(NDI_LIST_RADIUS, n)
        for k in range(n):  # small-loop(the axes)
            if radii[k] < 0:
                raise Error("ValueError: Radius must be a nonnegative integer.")
    return _Gauss(axes^, sigmas^, radii^, ndi_fmodes(r.mode_text(), n), r.f[unsafe_offset=NDI_F_OPTION])


def _gaussian_filter1d(r: NdiRequest, mut p: NdiProgram, where: String) raises:
    var axis = r.axis(len(p.dims), where)
    var sigma = r.f[unsafe_offset=NDI_F_SCALAR]
    if not (sigma > Float64(0)):
        raise Error("ValueError: " + where + ": sigma must be positive, got " + String(sigma))
    var order = r.option(0)
    var radius = r.option(1) if fn_given(r.q, NDI_Q_OPTION + 2) else _gauss_radius(sigma, r.f[unsafe_offset=NDI_F_OPTION])
    _gauss_check(order, radius)
    p.gaussian_line(0, 1, axis, sigma, order, radius, ndi_fmode(r.mode_text()))


def _gaussian_filter(r: NdiRequest, mut p: NdiProgram) raises:
    var g = _gauss(r, len(p.dims))
    var orders = r.ints(NDI_LIST_ORDER, len(g.axes))
    var cur = 0
    for k in range(len(g.axes)):  # small-loop(the axes)
        if g.sigmas[k] > _SIGMA_NONE:
            var to = _next(cur, 1, 0)
            g.line(p, cur, to, k, orders[k], g.fmodes[k])
            cur = to


def _gauss_terms(r: NdiRequest, mut p: NdiProgram, order: Int, first: Int, more: Int, where: String) raises:
    """For each filtered axis the Gaussian filter of order `order` on it and 0 on the other filtered axes, folded into
    buffer 3 in the axes' order: `first` for the first term, `more` for the later ones. An axis that is not filtered is
    not smoothed (scipy's documented meaning of `axes`)."""
    var g = _gauss(r, len(p.dims))
    for k in range(len(g.axes)):  # small-loop(the axes)
        if not (g.sigmas[k] > _SIGMA_NONE):
            raise Error("ValueError: " + where + ": sigma must be positive on every filtered axis")
    for term in range(len(g.axes)):  # small-loop(the axes)
        var cur = 0
        for k in range(len(g.axes)):  # small-loop(the axes)
            var to = _next(cur, 1, 2)
            # the modes are the terms': each term is one call of gaussian_filter with its own axis' mode
            g.line(p, cur, to, k, order if k == term else 0, g.fmodes[term])
            cur = to
        p.blend(first if term == 0 else more, 3, cur)


def _uniform_filter(r: NdiRequest, mut p: NdiProgram) raises:
    var axes = r.axes(len(p.dims))
    var sizes = r.ints(NDI_LIST_FIRST, len(axes))
    _flat_lines(r, p, NDI_LINE_MEAN, axes, sizes, r.ints(NDI_LIST_ORIGIN, len(axes)), 0, 1, 0)


def _flat_lines(r: NdiRequest, mut p: NdiProgram, kind: Int, axes: List[Int], sizes: List[Int], origins: List[Int],
                src: Int, first: Int, second: Int) raises:
    """A mean, minimum or maximum over a full box: one pass an axis of size above 1, in the axes' order."""
    var fmodes = ndi_fmodes(r.mode_text(), len(axes))
    var cur = src
    for k in range(len(axes)):  # small-loop(the axes)
        if sizes[k] < 1:
            raise Error("RuntimeError: incorrect filter size")
        if sizes[k] == 1:
            continue
        var at = sizes[k] // 2 + origins[k]
        if at < 0 or at >= sizes[k]:
            raise Error("ValueError: invalid origin")
        var to = _next(cur, first, second)
        p.line(kind, cur, to, axes[k], sizes[k], origins[k], fmodes[k])
        cur = to


def _filter1d(r: NdiRequest, mut p: NdiProgram, kind: Int, where: String) raises:
    var axis = r.axis(len(p.dims), where)
    var size = r.ints(NDI_LIST_FIRST, 1)[0]
    var origin = r.ints(NDI_LIST_ORIGIN, 1)[0]
    if size < 1:
        raise Error("RuntimeError: incorrect filter size")
    if size // 2 + origin < 0 or size // 2 + origin >= size:
        raise Error("ValueError: invalid origin")
    p.line(kind, 0, 1, axis, size, origin, ndi_fmode(r.mode_text()))


def _edge(mut p: NdiProgram, axis: Int, centre: Float32, fmodes: List[Int], src: Int, first: Int, second: Int) -> Int:
    """prewitt (centre 1) and sobel (centre 2): the difference along `axis`, then the sums along the others; the buffer
    the answer is in."""
    var rise: List[Float32] = [Float32(-1), Float32(0), Float32(1)]
    var smooth: List[Float32] = [Float32(1), centre, Float32(1)]
    var cur = first
    p.weighted_line(src, first, axis, rise, 0, fmodes[axis])
    for a in range(len(p.dims)):  # small-loop(the array's axes)
        if a != axis:
            var to = _next(cur, first, second)
            p.weighted_line(cur, to, a, smooth, 0, fmodes[a])
            cur = to
    return cur


def _gradient_magnitude(r: NdiRequest, mut p: NdiProgram) raises:
    """generic_gradient_magnitude with a named derivative: 1 prewitt, 2 sobel (the option is the centre weight)."""
    var rank = len(p.dims)
    var axes = r.axes(rank)
    var fmodes = ndi_fmodes(r.mode_text(), len(axes))
    for k in range(len(axes)):  # small-loop(the axes)
        var edge = _edge(p, axes[k], Float32(r.option(0)), List[Int](length=rank, fill=fmodes[k]), 0, 1, 2)
        p.blend(NDI_BLEND_SQUARE if k == 0 else NDI_BLEND_ADD_SQUARE, 3, edge)
    if len(axes) > 0:
        p.blend(NDI_BLEND_ROOT, 3, 0)


def _laplace(r: NdiRequest, mut p: NdiProgram) raises:
    var axes = r.axes(len(p.dims))
    var fmodes = ndi_fmodes(r.mode_text(), len(axes))
    var second: List[Float32] = [Float32(1), Float32(-2), Float32(1)]
    for k in range(len(axes)):  # small-loop(the axes)
        p.weighted_line(0, 1 if k == 0 else 2, axes[k], second, 0, fmodes[k])
        if k > 0:
            p.blend(NDI_BLEND_ADD, 1, 2)


# ---------------------------------------------------------------------------------------------------- windows


struct _Flat(Copyable, Movable):
    """The structuring element of a minimum, maximum or grey morphology call: a full box (one pass an axis) or a
    footprint over the filtered axes with, for a structure, the values it adds."""
    var axes: List[Int]
    var lengths: List[Int]
    var origins: List[Int]
    var box: Bool
    var kept: List[Bool]
    var structure: List[Float32]

    def __init__(out self, r: NdiRequest, rank: Int, mut result: FnResult, morphology: Bool) raises:
        self.axes = r.axes(rank)
        var n = len(self.axes)
        self.origins = r.ints(NDI_LIST_ORIGIN, n)
        self.box = True
        self.kept = List[Bool]()
        self.structure = List[Float32]()
        var footprint = r.array(1)
        var structure = r.array(2)
        var sized = r.form(NDI_LIST_FIRST) != NDI_FORM_NONE
        if footprint.given():
            if sized:
                result.notice(MEMBER_NOTICE_CATEGORY_USER, String(NDI_SIZE_IGNORED))
            if footprint.rank() != n:
                raise Error("RuntimeError: footprint.ndim (" + String(footprint.rank()) + ") must match len(axes) ("
                            + String(n) + ")")
            self.lengths = footprint.dims.copy()
            var held = fn_as_f32(footprint)
            self.kept = ndi_kept(FnArray(held.address, FN_F32, footprint.dims.copy()))
            _ = len(held.held)
            var some = False
            for k in range(len(self.kept)):  # driver-loop: over the footprint's elements (a parameter, not data)
                if self.kept[k]:
                    some = True
                else:
                    self.box = False
            if not some:
                raise Error("ValueError: All-zero footprint is not supported.")
        elif structure.given():
            self.lengths = structure.dims.copy()
        elif sized:
            self.lengths = r.ints(NDI_LIST_FIRST, n)
        elif morphology:
            raise Error("ValueError: size, footprint, or structure must be specified")
        else:
            raise Error("RuntimeError: no footprint provided")
        if structure.given():
            if structure.rank() != n or structure.dims != self.lengths:
                raise Error("RuntimeError: structure array has incorrect shape")
            self.box = False
            var held = fn_as_f32(structure)
            var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=held.address)
            for k in range(structure.count()):  # driver-loop: over the structure's elements (a parameter, not data)
                self.structure.append(src[unsafe_offset=k])
            _ = len(held.held)
            if not footprint.given():
                self.kept = ndi_all_kept(self.lengths)
        if not self.box:
            ndi_check_origins(self.lengths, self.origins, "invalid origin")

    def passes(self, r: NdiRequest, mut p: NdiProgram, least: Bool, mirrored: Bool, src: Int, first: Int,
               second: Int) raises -> Int:
        """The minimum (`least`) or maximum over the element, read back to front for `mirrored` (a dilation), from
        buffer `src` by way of `first` and `second`: the buffer its answer is in (never `src`)."""
        var rank = len(p.dims)
        var origins = ndi_mirrored_origins(self.lengths, self.origins) if mirrored else self.origins.copy()
        if self.box:
            var before = len(p.passes)
            _flat_lines(r, p, NDI_LINE_MIN if least else NDI_LINE_MAX, self.axes, self.lengths, origins, src, first,
                        second)
            if len(p.passes) == before:
                p.blend(NDI_BLEND_COPY, first, src)
            return p.answer
        var fmode = ndi_one_fmode(r.mode_text(), "A sequence of modes is not supported for non-separable footprints")
        var values = Int(self.structure.unsafe_ptr()) if len(self.structure) > 0 else 0
        var w = ndi_window(self.lengths, self.kept, values, Float32(-1.0) if least else Float32(1.0), self.axes, rank, mirrored)
        p.window(NDI_WINDOW_MIN if least else NDI_WINDOW_MAX, src, first, w, ndi_spread(origins, self.axes, rank, 0),
                 fmode)
        return first


def _extreme(r: NdiRequest, mut p: NdiProgram, mut result: FnResult, least: Bool) raises:
    var element = _Flat(r, len(p.dims), result, False)
    _ = element.passes(r, p, least, False, 0, 1, 0)


def _grey(r: NdiRequest, mut p: NdiProgram, mut result: FnResult, operation: Int) raises:
    """The grey morphology: an erosion is the minimum over the element, a dilation the maximum over the element read
    back to front."""
    var element = _Flat(r, len(p.dims), result, True)
    if operation == NDIMAGE_FN_GREY_EROSION:
        _ = element.passes(r, p, True, False, 0, 1, 0)
        return
    if operation == NDIMAGE_FN_GREY_DILATION:
        _ = element.passes(r, p, False, True, 0, 1, 0)
        return
    if operation == NDIMAGE_FN_MORPHOLOGICAL_GRADIENT or operation == NDIMAGE_FN_MORPHOLOGICAL_LAPLACE:
        var high = element.passes(r, p, False, True, 0, 1, 2)
        var low = element.passes(r, p, True, False, 0, _next(high, 1, 2), 3)
        if operation == NDIMAGE_FN_MORPHOLOGICAL_GRADIENT:
            p.blend(NDI_BLEND_LESS, high, low)
        else:
            p.blend(NDI_BLEND_ADD, high, low)
            p.blend(NDI_BLEND_LESS, high, 0)
            p.blend(NDI_BLEND_LESS, high, 0)
        return
    var opening = operation == NDIMAGE_FN_GREY_OPENING or operation == NDIMAGE_FN_WHITE_TOPHAT
    var half = element.passes(r, p, opening, not opening, 0, 1, 2)
    var whole = element.passes(r, p, not opening, opening, half, _next(half, 1, 2), half)
    if operation == NDIMAGE_FN_WHITE_TOPHAT:
        p.blend(NDI_BLEND_FROM, whole, 0)
    elif operation == NDIMAGE_FN_BLACK_TOPHAT:
        p.blend(NDI_BLEND_LESS, whole, 0)


def _rank(r: NdiRequest, mut p: NdiProgram, mut result: FnResult, operation: Int) raises:
    """rank_filter, median_filter and percentile_filter: scipy `_rank_filter` (the smallest and the largest are the
    minimum and the maximum filter)."""
    var rank = len(p.dims)
    var axes = r.axes(rank)
    var n = len(axes)
    var origins = r.ints(NDI_LIST_ORIGIN, n)
    var element = ndi_footprint(r, n, result, "RuntimeError: no footprint or filter size provided")
    ndi_check_origins(element.lengths, origins, "invalid origin")
    var w = ndi_window(element.lengths, element.kept, 0, Float32(1), axes, rank, False)
    var m = len(w.kept)
    var pick = r.option(0)
    if operation == NDIMAGE_FN_MEDIAN_FILTER:
        pick = m // 2
    elif operation == NDIMAGE_FN_PERCENTILE_FILTER:
        var percentile = r.f[unsafe_offset=NDI_F_OPTION]
        if percentile < Float64(0):
            percentile += Float64(100)
        if not (percentile >= Float64(0) and percentile <= Float64(100)):
            raise Error("RuntimeError: invalid percentile")
        pick = m - 1 if percentile == Float64(100) else Int(identical_mul64(Float64(m), percentile) / Float64(100))
    if pick < 0:
        pick += m
    if pick < 0 or pick >= m:
        raise Error("RuntimeError: rank not within filter footprint size")
    var least = pick == 0
    var most = pick == m - 1
    if (least or most) and m == len(element.kept):  # a full box: one pass an axis, as minimum_filter's and maximum_filter's
        _flat_lines(r, p, NDI_LINE_MIN if least else NDI_LINE_MAX, axes, element.lengths, origins, 0, 1, 0)
        return
    var fmode = ndi_one_fmode(r.mode_text(), "A sequence of modes is not supported " + (
        "for non-separable footprints" if least or most else "by non-separable rank filters"))
    var spread = ndi_spread(origins, axes, rank, 0)
    if least:
        p.window(NDI_WINDOW_MIN, 0, 1, w, spread, fmode)
    elif most:
        p.window(NDI_WINDOW_MAX, 0, 1, w, spread, fmode)
    else:
        p.ranked(0, 1, w, spread, fmode, pick)


# ---------------------------------------------------------------------------------------------------- the entry


def _form(r: NdiRequest, mut p: NdiProgram, mut result: FnResult, operation: Int, there: Int = _HERE) raises:
    """The call's program (`there`: `_correlate1d`'s)."""
    if operation == NDIMAGE_FN_CORRELATE1D:
        _correlate1d(r, p, False, _where("correlate1d"), there)
    elif operation == NDIMAGE_FN_CONVOLVE1D:
        _correlate1d(r, p, True, _where("convolve1d"), there)
    elif operation == NDIMAGE_FN_CORRELATE or operation == NDIMAGE_FN_CONVOLVE:
        _correlate(r, p, operation == NDIMAGE_FN_CONVOLVE, there)
    elif operation == NDIMAGE_FN_GAUSSIAN_FILTER1D:
        _gaussian_filter1d(r, p, _where("gaussian_filter1d"))
    elif operation == NDIMAGE_FN_GAUSSIAN_FILTER:
        _gaussian_filter(r, p)
    elif operation == NDIMAGE_FN_UNIFORM_FILTER1D:
        _filter1d(r, p, NDI_LINE_MEAN, _where("uniform_filter1d"))
    elif operation == NDIMAGE_FN_UNIFORM_FILTER:
        _uniform_filter(r, p)
    elif operation == NDIMAGE_FN_PREWITT or operation == NDIMAGE_FN_SOBEL:
        var sobel = operation == NDIMAGE_FN_SOBEL
        var axis = r.axis(len(p.dims), _where("sobel" if sobel else "prewitt"))
        _ = _edge(p, axis, Float32(2.0) if sobel else Float32(1.0), ndi_fmodes(r.mode_text(), len(p.dims)), 0, 1, 0)
    elif operation == NDIMAGE_FN_LAPLACE:
        _laplace(r, p)
    elif operation == NDIMAGE_FN_GAUSSIAN_LAPLACE:
        _gauss_terms(r, p, 2, NDI_BLEND_COPY, NDI_BLEND_ADD, _where("gaussian_laplace"))
    elif operation == NDIMAGE_FN_GENERIC_GRADIENT_MAGNITUDE:
        _gradient_magnitude(r, p)
    elif operation == NDIMAGE_FN_GAUSSIAN_GRADIENT_MAGNITUDE:
        _gauss_terms(r, p, 1, NDI_BLEND_SQUARE, NDI_BLEND_ADD_SQUARE, _where("gaussian_gradient_magnitude"))
        if len(p.passes) > 0:
            p.blend(NDI_BLEND_ROOT, 3, 0)
    elif operation == NDIMAGE_FN_MINIMUM_FILTER1D:
        _filter1d(r, p, NDI_LINE_MIN, _where("minimum_filter1d"))
    elif operation == NDIMAGE_FN_MAXIMUM_FILTER1D:
        _filter1d(r, p, NDI_LINE_MAX, _where("maximum_filter1d"))
    elif operation == NDIMAGE_FN_MINIMUM_FILTER or operation == NDIMAGE_FN_MAXIMUM_FILTER:
        _extreme(r, p, result, operation == NDIMAGE_FN_MINIMUM_FILTER)
    elif operation <= NDIMAGE_FN_PERCENTILE_FILTER:
        _rank(r, p, result, operation)
    else:
        _grey(r, p, result, operation)


def _run_program[DEVICE: Bool](p: NdiProgram, src: Int, dst: Int) raises:
    comptime if DEVICE:
        ndi_run_device([src], p, dst)
    else:
        ndi_run_host([src], p, dst)


def _magnitude_term(r: NdiRequest, mut p: NdiProgram, operation: Int, term: Int) raises:
    """The derivative along filtered axis `term` alone, the linear step of the two gradient magnitudes (the program's answer
    is its last pass's)."""
    if operation == NDIMAGE_FN_GENERIC_GRADIENT_MAGNITUDE:
        var rank = len(p.dims)
        var axes = r.axes(rank)
        var fmodes = ndi_fmodes(r.mode_text(), len(axes))
        _ = _edge(p, axes[term], Float32(r.option(0)), List[Int](length=rank, fill=fmodes[term]), 0, 1, 2)
        return
    var g = _gauss(r, len(p.dims))
    var cur = 0
    for k in range(len(g.axes)):  # small-loop(the axes)
        if not (g.sigmas[k] > _SIGMA_NONE):
            raise Error("ValueError: " + _where("gaussian_gradient_magnitude")
                        + ": sigma must be positive on every filtered axis")
        var to = _next(cur, 1, 2)
        g.line(p, cur, to, k, 1 if k == term else 0, g.fmodes[term])
        cur = to


def _pairs_refuse(r: NdiRequest, operation: Int) raises:
    """The filters that compare numbers refuse complex ones, in scipy's words."""
    if operation >= NDIMAGE_FN_MINIMUM_FILTER1D:
        # (scipy's grey morphology asks for its element before it looks at the input)
        if (operation >= NDIMAGE_FN_GREY_EROSION and not r.array(1).given() and not r.array(2).given()
                and r.form(NDI_LIST_FIRST) == NDI_FORM_NONE):
            raise Error("ValueError: size, footprint, or structure must be specified")
        raise Error("TypeError: Complex type not supported")


def _weights_there(r: NdiRequest, operation: Int, ctx: DeviceContext) raises -> NdiTaps:
    """The weights of a call lent an array on the device, wherever they lie."""
    var w = r.array(1)
    var lent = on_device(w.dtype)
    w.dtype &= ~DEVICE_ARRAY_BIT
    var line = operation <= NDIMAGE_FN_CONVOLVE1D
    if w.count() < 1 or (line and w.rank() != 1):
        if line:
            raise Error("RuntimeError: no filter weights given")
        _refuse_weights_rank(w.rank(), len(r.axes(r.array(0).rank())))
    var convolve = operation == NDIMAGE_FN_CONVOLVE1D or operation == NDIMAGE_FN_CONVOLVE
    return NdiTaps(ctx, w, lent, line, convolve, not convolve)


def _filter_pairs_there(r: NdiRequest, operation: Int, x: FnArray, lent: Bool) raises -> Int:
    """`_filter_pairs` of a call lent its input or its weights on the device (`x`: its dtype the plain one; `lent`: it lies
    there): the same passes and the same sums, every part and the answer on the device, but for a caller's `output`, which is
    filled from a host field."""
    _pairs_refuse(r, operation)
    var magnitude = (operation == NDIMAGE_FN_GENERIC_GRADIENT_MAGNITUDE
                     or operation == NDIMAGE_FN_GAUSSIAN_GRADIENT_MAGNITUDE)
    var wide = x.dtype == FN_F64 or x.dtype == FN_C128
    var dtype = FN_C128 if wide else FN_C64
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [dtype]
    var result = FnResult(names^, dtypes^)
    var ctx = process_ctx[IMAGE_CTX_SLOT]()
    var weighted = operation <= NDIMAGE_FN_CONVOLVE
    var taps = List[NdiTaps]()
    if weighted:
        taps.append(_weights_there(r, operation, ctx))
    var both = weighted and len(taps[0].parts) == 2  # complex weights
    var n = x.count()
    var kept = LentAnswers(r.a[unsafe_offset=_A_OUTPUT] == 0)
    var dst = kept.alloc(result, 0, x.dims)
    var room = max(n, 1)
    # the input's parts, the answer's, a term's, and a product to be added
    var words = ndi_words_there(ctx, x, lent)
    var held = List[DeviceBuffer[DType.float32]]()
    for _ in range(7):  # small-loop(the call's seven arrays)
        held.append(ctx.enqueue_create_buffer[DType.float32](room))
    var part: List[Int] = [Int(words.unsafe_ptr()), 0]
    if ndi_is_complex(x):
        part = [Int(held[0].unsafe_ptr()), Int(held[1].unsafe_ptr())]
        if n > 0:
            np_there[NP_APART](ctx, n, part[0], part[1], part[0], part[0], Int(words.unsafe_ptr()))
    var re = Int(held[2].unsafe_ptr())
    var im = Int(held[3].unsafe_ptr())
    var made = Int(held[6].unsafe_ptr())
    ctx.enqueue_memset(held[2], Float32(0))
    ctx.enqueue_memset(held[3], Float32(0))
    var terms = len(r.axes(x.rank())) if magnitude else 1
    for term in range(terms):  # small-loop(the axes of a magnitude)
        # (what is not a magnitude is its one term)
        var tr = Int(held[4].unsafe_ptr()) if magnitude else re
        var ti = Int(held[5].unsafe_ptr()) if magnitude else im
        for a in range(2 if ndi_is_complex(x) else 1):  # small-loop(the input's parts)
            for b in range(2 if both else 1):  # small-loop(the weights' parts)
                var own = NdiOwnRequest(r)
                if a == 1:
                    own.floats[0] = Float64(0)
                var asked = own.request()
                var p = NdiProgram(x.dims, asked.cval())
                if magnitude:
                    _magnitude_term(asked, p, operation, term)
                else:
                    _form(asked, p, result, operation, taps[0].kinds[b] if weighted else _HERE)
                var first = a == 0 or (b == 0 and not both)
                var to = made
                if first:
                    to = tr if a == b else ti
                if n > 0:
                    ndi_run_device([part[a]], p, to, True, True, taps[0].address(b) if weighted else 0)  # (waits)
                    if not first and a == b:
                        np_there[NP_LESS](ctx, n, tr, tr, made, tr, tr)
                    elif not first:
                        np_there[NP_ADD](ctx, n, ti, ti, made, ti, ti)
                own.keep()
        if magnitude and n > 0:
            np_there[NP_SQUARES](ctx, n, re, im, tr, ti, re)
    if terms == 0:
        re = part[0]  # (no axis is filtered: scipy answers the input)
        im = part[1]
    elif magnitude and n > 0:
        np_there[NP_ROOT](ctx, n, re, im, re, re, re)
    if n > 0:
        var home = List[DeviceBuffer[DType.uint64]]()  # the pairs of an answer that a caller's `output` takes
        var to = dst
        if not kept.there:
            home.append(ctx.enqueue_create_buffer[DType.uint64](2 * n if wide else n))
            to = Int(home[0].unsafe_ptr())
        if wide:
            np_there[NP_WEAVE_WIDE](ctx, n, re, im, re, re, to)
        else:
            np_there[NP_WEAVE](ctx, n, re, im, re, re, to)
        if kept.there:
            device_answer_end(ctx, dst, n, dtype)
        else:
            ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=home[0])
            ctx.synchronize()
        _ = home^  # written and read by the launch and the copy above
    kept.give(result)
    _ = held^  # every array's words, read by the launches above, which were waited for
    _ = words^
    _ = len(taps)
    return result.mint()


def _filter_pairs[DEVICE: Bool](r: NdiRequest, operation: Int, x: FnArray) raises -> Int:
    """A linear filter of a complex input, or with complex weights (lane w797): scipy `_complex_via_real_components`, the
    parts through the real filter's own passes (cval belongs to the real part: an imaginary part continues with 0), then
    the complex sums; correlate and correlate1d conjugate complex weights, as scipy. The gradient magnitudes take the root
    of the sum of the complex derivatives' squares, as scipy's complex arithmetic does. The other filters compare numbers:
    refused in scipy's words."""
    var magnitude = (operation == NDIMAGE_FN_GENERIC_GRADIENT_MAGNITUDE
                     or operation == NDIMAGE_FN_GAUSSIAN_GRADIENT_MAGNITUDE)
    _pairs_refuse(r, operation)
    var wide = x.dtype == FN_F64 or x.dtype == FN_C128
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [FN_C128 if wide else FN_C64]
    var result = FnResult(names^, dtypes^)
    var parts = ndi_parts[DEVICE](x)
    var weighted = operation <= NDIMAGE_FN_CONVOLVE
    var weights = NdiParts(FnF32(0, List[Float32]()))
    if weighted:
        weights = ndi_weights(r.array(1), operation == NDIMAGE_FN_CORRELATE1D or operation == NDIMAGE_FN_CORRELATE)
    var none = List[Float32]()
    var n = x.count()
    var re = List[Float32](length=max(n, 1), fill=Float32(0))
    var im = List[Float32](length=max(n, 1), fill=Float32(0))
    var made = List[Float32](length=max(n, 1), fill=Float32(0))
    var terms = len(r.axes(x.rank())) if magnitude else 1
    for term in range(terms):  # small-loop(the axes of a magnitude)
        var tr = List[Float32](length=max(n, 1), fill=Float32(0))
        var ti = List[Float32](length=max(n, 1), fill=Float32(0))
        for a in range(2):  # small-loop(the input's two parts)
            if a == 1 and not parts.is_complex():
                continue
            for b in range(2):  # small-loop(the weights' two parts)
                if b == 1 and not weights.is_complex():
                    continue
                var own = NdiOwnRequest(r)
                if weighted:
                    own.array(1, weights.address(b), FN_F32)
                if a == 1:
                    own.floats[0] = Float64(0)
                var part = own.request()
                var p = NdiProgram(x.dims, part.cval())
                if magnitude:
                    _magnitude_term(part, p, operation, term)
                else:
                    _form(part, p, result, operation)
                # (re + i im)(wr + i wi): the first product of each part is that part, the second is added to it
                var first = a == 0 or (b == 0 and not weights.is_complex())
                var to = Int(made.unsafe_ptr())
                if first:
                    to = Int(tr.unsafe_ptr()) if a == b else Int(ti.unsafe_ptr())
                if p.n > 0:
                    _run_program[DEVICE](p, parts.address(a), to)
                    if not first and a == b:
                        np_run[NP_LESS, DEVICE](n, tr, none, made, none)
                    elif not first:
                        np_run[NP_ADD, DEVICE](n, ti, none, made, none)
                own.keep()
        if magnitude and n > 0:
            np_run[NP_SQUARES, DEVICE](n, re, im, tr, ti)
        elif not magnitude:
            swap(re, tr)
            swap(im, ti)
    if terms == 0:
        swap(re, parts.re)  # (no axis is filtered: scipy answers the input)
        swap(im, parts.im)
    elif magnitude and n > 0:
        np_run[NP_ROOT, DEVICE](n, re, im, none, none)
    var dst = result.alloc(0, x.dims)
    ndi_weave[DEVICE](re, im, n, wide, dst)
    _ = len(parts.held.held)  # read through their addresses above
    _ = len(parts.re)
    _ = len(weights.held.held)
    _ = len(weights.re)
    return result.mint()


def _filter[DEVICE: Bool](r: NdiRequest, operation: Int) raises -> Int:
    """One filter call: its program over the input, the answer in the input's float dtype."""
    var x = ndi_input(r, "mojolearn.ndimage")
    var lent = on_device(x.dtype)  # lane w891: a float32 input lent on the device (core/device_lent.mojo)
    x.dtype &= ~DEVICE_ARRAY_BIT
    var weights_there = operation <= NDIMAGE_FN_CONVOLVE and on_device(r.q[unsafe_offset=NDI_Q_ARRAY + 9])
    if ndi_is_complex(x) or (operation <= NDIMAGE_FN_CONVOLVE and ndi_is_complex(r.array(1))) or (
            weights_there and r.q[unsafe_offset=NDI_Q_ARRAY + 9] & ~DEVICE_ARRAY_BIT == FN_C64):
        comptime if DEVICE:
            if lent or weights_there:
                return _filter_pairs_there(r, operation, x, lent)
        return _filter_pairs[DEVICE](r, operation, x)
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [FN_F32]
    var result = FnResult(names^, dtypes^)
    var p = NdiProgram(x.dims, r.cval())
    var taps = List[NdiTaps]()
    comptime if DEVICE:
        if weights_there:
            taps.append(_weights_there(r, operation, process_ctx[IMAGE_CTX_SLOT]()))
    _form(r, p, result, operation, taps[0].kinds[0] if weights_there else _HERE)
    # (the caller's `output` is filled from the host field: image/ndi_output.mojo; a float64 input's answer is widened there)
    var kept = LentAnswers((lent or (weights_there and x.dtype != FN_F64)) and r.a[unsafe_offset=_A_OUTPUT] == 0)
    var dst = kept.alloc(result, 0, x.dims)
    if p.n > 0:
        var xf = fn_as_f32(x)
        comptime if DEVICE:
            ndi_run_device([xf.address], p, dst, lent, kept.there, taps[0].address(0) if weights_there else 0)
            _ = len(taps)  # the weights' words, read by the launches above
        else:
            ndi_run_host([xf.address], p, dst)
        _ = len(xf.held)  # read through its address above
    kept.give(result)
    if x.dtype == FN_F64:
        fn_result_widen_f64(Int(MutPointer(to=result)), 0)
    return result.mint()


def _binary[DEVICE: Bool](r: NdiRequest, operation: Int) raises -> Int:
    """The binary morphology (image/ndi_binary_entry.mojo)."""
    if operation == NDIMAGE_FN_BINARY_EROSION:
        return ndi_morphology_call[DEVICE](r, True, False, r.option(0), _where("binary_erosion"))
    if operation == NDIMAGE_FN_BINARY_DILATION:
        return ndi_morphology_call[DEVICE](r, False, False, r.option(0), _where("binary_dilation"))
    if operation == NDIMAGE_FN_BINARY_OPENING:
        return ndi_morphology_call[DEVICE](r, True, True, r.option(0), _where("binary_opening"))
    if operation == NDIMAGE_FN_BINARY_CLOSING:
        return ndi_morphology_call[DEVICE](r, False, True, r.option(0), _where("binary_closing"))
    if operation == NDIMAGE_FN_BINARY_HIT_OR_MISS:
        return ndi_hit_or_miss_call[DEVICE](r)
    if operation == NDIMAGE_FN_BINARY_PROPAGATION:
        return ndi_morphology_call[DEVICE](r, False, False, 0, _where("binary_propagation"))
    if operation == NDIMAGE_FN_GENERATE_BINARY_STRUCTURE:
        return ndi_generate_structure_call(r)
    return ndi_iterate_structure_call[DEVICE](r)


def ndimage_fn_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry (module note): one call per public call; the result word is the RESULT it mints."""
    try:
        if (na != NDIMAGE_FN_ADDRESSES or np != NDIMAGE_FN_INTS or nf != NDIMAGE_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: ndimage function entry: the request layout differs")
        if operation < 0 or operation >= NDIMAGE_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown ndimage function " + String(operation))
        var r = NdiRequest(aa, pp, ff)
        var minted: Int
        if operation < NDIMAGE_FN_FOURIER_GAUSSIAN:
            minted = _filter[DEVICE](r, operation)
        elif operation == NDIMAGE_FN_FOURIER_GAUSSIAN:
            minted = ndi_fourier_call[DEVICE](r, NDI_FOURIER_GAUSSIAN, _where("fourier_gaussian"))
        elif operation == NDIMAGE_FN_FOURIER_UNIFORM:
            minted = ndi_fourier_call[DEVICE](r, NDI_FOURIER_UNIFORM, _where("fourier_uniform"))
        elif operation == NDIMAGE_FN_FOURIER_ELLIPSOID:
            minted = ndi_fourier_call[DEVICE](r, NDI_FOURIER_DISC, _where("fourier_ellipsoid"))
        elif operation == NDIMAGE_FN_FOURIER_SHIFT:
            minted = ndi_fourier_call[DEVICE](r, NDI_FOURIER_SHIFT, _where("fourier_shift"))
        elif operation <= NDIMAGE_FN_ROTATE:
            var turned = operation == NDIMAGE_FN_ROTATE
            minted = ndi_move_call[DEVICE](r, turned, _where("rotate" if turned else "shift"))
        elif operation <= NDIMAGE_FN_ITERATE_STRUCTURE:
            minted = _binary[DEVICE](r, operation)
        elif operation == NDIMAGE_FN_DISTANCE_TRANSFORM_EDT:
            minted = ndi_distance_call[DEVICE](r, NDI_EUCLIDEAN, False, _where("distance_transform_edt"))
        elif operation == NDIMAGE_FN_DISTANCE_TRANSFORM_CDT:
            minted = ndi_distance_call[DEVICE](r, ndi_chamfer_metric(r), False, _where("distance_transform_cdt"))
        elif operation == NDIMAGE_FN_DISTANCE_TRANSFORM_BF:
            minted = ndi_distance_call[DEVICE](r, r.option(0), True, _where("distance_transform_bf"))
        elif operation < NDIMAGE_FN_FIND_OBJECTS:
            minted = ndi_measure_call[DEVICE](r, operation - NDIMAGE_FN_MEASURE, "mojolearn.ndimage")
        elif operation == NDIMAGE_FN_FIND_OBJECTS:
            minted = ndi_find_objects_call[DEVICE](r, _where("find_objects"))
        elif operation == NDIMAGE_FN_VALUE_INDICES:
            minted = ndi_value_indices_call[DEVICE](r, _where("value_indices"))
        elif operation == NDIMAGE_FN_WATERSHED_IFT:
            minted = ndi_watershed_call[DEVICE](r, _where("watershed_ift"))
        else:
            minted = ndi_program_call[DEVICE](r, operation - NDIMAGE_FN_PROGRAM)
        if r.a[unsafe_offset=_A_OUTPUT] != 0 or r.a[unsafe_offset=_A_INDICES] != 0:
            var output = fn_array(r.a, r.q, _A_OUTPUT, _Q_OUTPUT, _Q_OUTPUT + 9)
            var indices = fn_array(r.a, r.q, _A_INDICES, _Q_INDICES, _Q_INDICES + 9)
            var metric = operation - NDIMAGE_FN_DISTANCE_TRANSFORM_EDT if (
                operation >= NDIMAGE_FN_DISTANCE_TRANSFORM_EDT and operation <= NDIMAGE_FN_DISTANCE_TRANSFORM_BF) else -1
            minted = ndi_landed(minted, "out" if metric < 0 else "distance_transform", output, "feature_transform", indices,
                                metric)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
