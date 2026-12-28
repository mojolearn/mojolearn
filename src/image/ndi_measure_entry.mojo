# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ndimage's MEASUREMENTS (lane w753, 2026-12-23): SciPy 1.18.1's scipy/ndimage/_measurements.py sum_labels, mean,
variance, standard_deviation, minimum, maximum, extrema, minimum_position, maximum_position, median, center_of_mass and
histogram (core/schema/functions/ndimage_measure.json), each a few steps of a column (image/ndi_measure_plan.mojo),
written once over the host's and the device's.

The request's own words (image/ndi_admit.mojo): array 0 the input and 1 the labels (float64), list 0 the index (its
shape at ints 20 .. 28), int 0 histogram's bins, floats 2 and 3 its min and max.
Without labels the whole input is one group; with labels and no index the elements whose label is above 0 are
(scipy's rules). The input and the labels broadcast against each other. A position and a centre of mass are a tuple with a
number for each axis, for a sequence of labels a list of them, as scipy's."""
from std.builtin.sort import sort

from core.d64_words import dw
from core.fn_entry_kit import FN_F64, FN_I64, FnArray, FnResult, fn_shape_text
from core.result_array import ResultNesting
from image.host.ndi_measure_host import NdiMeasureHost
from image.ndi_admit import (
    NDI_FORM_NONE, NDI_FORM_SEQUENCE, NDI_F_OPTION, NDI_F_SCALAR, NDI_LIST_FIRST, NDI_MAX_ELEMENTS, NdiRequest, ndi_input,
)
from image.ndi_lent import ImageArg, ImageFields, image_arg64
from image.ndi_measure import (
    MEASURE_LEAST, MEASURE_MOMENT, MEASURE_MOST, MEASURE_OVER_COUNT, MEASURE_OVER_SUM, MEASURE_RAW, MEASURE_ROOT,
    MEASURE_SQUARES, MEASURE_SUM, measure_key,
)
from image.ndi_measure_device import NdiMeasureDevice
from image.ndi_measure_plan import NdiLent, NdiMeasure, NdiMeasureColumn
from image.ndi_objects_entry import ndi_nested_mint, ndi_tuples

# ---- the functions, from the table's first measurement on (image/ndi_entry.mojo)
comptime NDI_MEASURE_SUM = 0
comptime NDI_MEASURE_MEAN = 1
comptime NDI_MEASURE_VARIANCE = 2
comptime NDI_MEASURE_DEVIATION = 3
comptime NDI_MEASURE_MINIMUM = 4
comptime NDI_MEASURE_MAXIMUM = 5
comptime NDI_MEASURE_EXTREMA = 6
comptime NDI_MEASURE_MINIMUM_POSITION = 7
comptime NDI_MEASURE_MAXIMUM_POSITION = 8
comptime NDI_MEASURE_MEDIAN = 9
comptime NDI_MEASURE_CENTER = 10
comptime NDI_MEASURE_HISTOGRAM = 11

comptime _Q_INDEX_SHAPE = 20


def measure_plan(r: NdiRequest, mut shape: List[Int], mut held: List[ImageArg], where: String,
                 comprehension: Bool = False) raises -> NdiMeasure:
    """The call's array, labels and groups; `shape`: the index's (none for a number or None); `held`: the two arrays' float64
    words, which the caller names after the last step that reads them. `comprehension`:
    labeled_comprehension's (image/ndi_program_entry.mojo), which serves an empty input and has words of its own for shapes that
    do not broadcast."""
    var x = ndi_input(r, where)
    var labels = r.array(1)
    var form = r.form(NDI_LIST_FIRST)
    if form != NDI_FORM_NONE and not labels.given():
        raise Error("ValueError: index without defined labels")
    var dims = x.dims.copy()
    if labels.given():
        try:
            dims = _common(x.dims, labels.dims)
        except problem:
            if comprehension:
                raise Error("ValueError: input and labels must have the same shape (excepting dimensions with width 1)")
            raise problem^
    var strides = List[Int](length=len(dims), fill=1)
    var n = 1
    for a in range(len(dims) - 1, -1, -1):  # small-loop(the array's axes)
        strides[a] = n
        if dims[a] > 0 and n > NDI_MAX_ELEMENTS // dims[a]:
            raise Error("ValueError: " + where + ": input and labels broadcast to shape " + fn_shape_text(dims)
                        + "; at most " + String(NDI_MAX_ELEMENTS) + " elements are supported")
        n *= dims[a]
    if n == 0 and not comprehension:
        raise Error("ValueError: " + where + ": input is empty, shape " + fn_shape_text(dims))
    var keys = List[UInt64]()
    var wanted: List[Int32] = [Int32(0)]
    if form != NDI_FORM_NONE:
        var asked: List[Float64] = [r.f[unsafe_offset=NDI_F_SCALAR]]
        if form == NDI_FORM_SEQUENCE:
            asked = r.items(NDI_LIST_FIRST)
            for a in range(r.q[unsafe_offset=_Q_INDEX_SHAPE]):  # small-loop(the index's axes)
                shape.append(r.q[unsafe_offset=_Q_INDEX_SHAPE + 1 + a])
        keys = _distinct(asked)
        wanted = List[Int32](capacity=len(asked))
        for j in range(len(asked)):  # driver-loop: over the labels asked for (a parameter, not data)
            wanted.append(Int32(_find(keys, measure_key(dw(asked[j])))))
    held.append(image_arg64(x))
    var lent = _lent(x, held[0], dims, strides)
    var lent_labels = NdiLent(0, 0, List[Int32](), False)
    if labels.given():
        held.append(image_arg64(labels))
        lent_labels = _lent(labels, held[1], dims, strides)
    return NdiMeasure(lent^, lent_labels^, dims^, strides^, n, labels.given() and form == NDI_FORM_NONE, keys^, wanted^)


def _common(a: List[Int], b: List[Int]) raises -> List[Int]:
    """The shape two arrays broadcast to (NumPy's rule and words)."""
    var rank = max(len(a), len(b))
    var dims = List[Int](length=rank, fill=1)
    for k in range(rank):  # small-loop(the arrays' axes, from the last)
        var p = a[len(a) - 1 - k] if k < len(a) else 1
        var q = b[len(b) - 1 - k] if k < len(b) else 1
        if p != q and p != 1 and q != 1:
            raise Error("ValueError: shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between "
                        + "arg 0 with shape " + fn_shape_text(a) + " and arg 1 with shape " + fn_shape_text(b) + ".")
        dims[rank - 1 - k] = q if p == 1 else p
    return dims^


def _lent(x: FnArray, words: ImageArg, dims: List[Int], strides: List[Int]) -> NdiLent:
    """The array, its float64 `words`, as the columns read it: as it lies, or by the steps that repeat it over the common
    shape."""
    var spread = List[Int32]()
    if x.dims != dims:
        var rank = len(dims)
        for a in range(rank):  # small-loop(the array's axes)
            spread.append(Int32(dims[a]))
        for a in range(rank):  # small-loop(the array's axes)
            spread.append(Int32(strides[a]))
        var steps = List[Int32](length=rank, fill=Int32(0))
        var step = 1
        for k in range(len(x.dims)):  # small-loop(the array's own axes, from the last)
            var own = x.dims[len(x.dims) - 1 - k]
            if own != 1:
                steps[rank - 1 - k] = Int32(step)
            step *= own
        for a in range(rank):  # small-loop(the array's axes)
            spread.append(steps[a])
    return NdiLent(words.address, x.count(), spread^, words.there)


def _distinct(asked: List[Float64]) -> List[UInt64]:
    """The labels' keys, distinct and ascending."""
    var every = List[UInt64](capacity=len(asked))
    for j in range(len(asked)):  # driver-loop: over the labels asked for (a parameter, not data)
        every.append(measure_key(dw(asked[j])))
    var n = len(every)

    def ascending(a: UInt64, b: UInt64) {imm n} -> Bool:
        _ = n
        return a < b

    sort(Span(every), ascending)
    var kept = List[UInt64]()
    for j in range(n):  # driver-loop: over the labels asked for (a parameter, not data)
        if j == 0 or every[j] != every[j - 1]:
            kept.append(every[j])
    return kept^


def _find(keys: List[UInt64], key: UInt64) -> Int:
    var lo = 0
    var hi = len(keys) - 1
    while lo < hi:  # small-loop(a binary search over the labels asked for)
        var mid = (lo + hi) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _one(name: String, dtype: Int, there: Bool) -> ImageFields:
    """One output; `there`: an array answer stays on the device (a number and scipy's tuples are host values)."""
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [dtype]
    return ImageFields(FnResult(names^, dtypes^), there)


def _more(shape: List[Int], last: Int) -> List[Int]:
    var found = shape.copy()
    found.append(last)
    return found^


def _words[C: NdiMeasureColumn, KIND: Int](mut c: C, how: Int, dst: Int, stays: Bool) raises:
    """One word for each label from one fold."""
    c.fold[KIND](1, 0)
    c.begin(1)
    c.answer(1, how, 0)
    c.finish(dst, stays)


def _positions[C: NdiMeasureColumn](mut c: C, mut result: FnResult, mut nesting: ResultNesting, which: Int, count: Int,
                                    rank: Int, listed: Bool) raises:
    """The positions of the latest fold as output `which`: a tuple, or a list of one for each label asked for."""
    var found = List[Int64](length=count * rank, fill=Int64(0))
    c.places(1, Int(found.unsafe_ptr()))
    ndi_tuples(result, nesting, which, found, rank, listed)


def _measured[C: NdiMeasureColumn](r: NdiRequest, which: Int, where: String) raises -> Int:
    var shape = List[Int]()
    var held = List[ImageArg]()
    var plan = measure_plan(r, shape, held, where)
    var minted = _answered[C](r, which, where, plan, shape)
    _ = len(held)  # the arrays' words, read through their addresses above; every queue drained
    return minted


def _answered[C: NdiMeasureColumn](r: NdiRequest, which: Int, where: String, plan: NdiMeasure, shape: List[Int]) raises -> Int:
    var rank = len(plan.dims)
    var listed = len(shape) > 0  # a sequence of labels was asked for
    var lent = plan.x.there or plan.labels.there
    var stays = lent and listed  # (a number is a host value)
    if which == NDI_MEASURE_EXTREMA:
        var names: List[String] = [String("minimums"), String("maximums"), String("min_positions"),
                                   String("max_positions")]
        var dtypes: List[Int] = [FN_F64, FN_F64, FN_I64, FN_I64]
        var result = ImageFields(FnResult(names^, dtypes^), stays)
        var low = result.alloc(0, shape)
        var high = result.alloc(1, shape)
        var nesting = ResultNesting()
        var c = C(plan, False)
        _words[C, MEASURE_LEAST](c, MEASURE_RAW, low, stays)
        _positions(c, result.fields, nesting, 2, len(plan.wanted), rank, listed)
        _words[C, MEASURE_MOST](c, MEASURE_RAW, high, stays)
        _positions(c, result.fields, nesting, 3, len(plan.wanted), rank, listed)
        result.kept.give(result.fields)
        return ndi_nested_mint(result.fields, nesting)
    if which == NDI_MEASURE_MINIMUM_POSITION or which == NDI_MEASURE_MAXIMUM_POSITION:
        var result = _one("out", FN_I64, False)
        var nesting = ResultNesting()
        var c = C(plan, False)
        if which == NDI_MEASURE_MINIMUM_POSITION:
            c.fold[MEASURE_LEAST](1, 0)
        else:
            c.fold[MEASURE_MOST](1, 0)
        _positions(c, result.fields, nesting, 0, len(plan.wanted), rank, listed)
        return ndi_nested_mint(result.fields, nesting)
    if which == NDI_MEASURE_CENTER:
        var result = _one("out", FN_F64, False)
        var nesting = ResultNesting()
        var found = List[Float64](length=len(plan.wanted) * rank, fill=Float64(0))
        var c = C(plan, False)
        c.fold[MEASURE_SUM](0, 0)
        c.begin(rank)
        for a in range(rank):  # driver-loop: over the array's axes
            c.fold[MEASURE_MOMENT](1, a)
            c.answer(1, MEASURE_OVER_SUM, a)
        c.finish(Int(found.unsafe_ptr()), False)
        ndi_tuples(result.fields, nesting, 0, found, rank, listed)
        return ndi_nested_mint(result.fields, nesting)
    if which == NDI_MEASURE_HISTOGRAM:
        var bins = r.option(0)
        var low = r.f[unsafe_offset=NDI_F_OPTION]
        var high = r.f[unsafe_offset=NDI_F_OPTION + 1]
        if bins < 1:
            raise Error("ValueError: " + where + ": bins must be at least 1, got " + String(bins))
        if not (low < high and high - low < Float64(1.7976931348623157e308)):
            raise Error("ValueError: " + where + ": min must be below max, both finite, got " + String(low) + " and "
                        + String(high))
        if max(len(plan.wanted), plan.groups()) > 2147483647 // bins:
            raise Error("ValueError: " + where + ": " + String(len(plan.wanted)) + " histograms of " + String(bins)
                        + " bins are too many")
        var result = _one("out", FN_I64, lent)
        var dst = result.alloc(0, _more(shape, bins))
        var c = C(plan, False)
        c.histogram(bins, low, high, dst, lent)
        return result.mint()
    var result = _one("out", FN_F64, stays)
    var dst = result.alloc(0, shape)
    var c = C(plan, which == NDI_MEASURE_MEDIAN)
    if which == NDI_MEASURE_MEDIAN:
        c.median(dst, stays)
    elif which == NDI_MEASURE_MINIMUM:
        _words[C, MEASURE_LEAST](c, MEASURE_RAW, dst, stays)
    elif which == NDI_MEASURE_MAXIMUM:
        _words[C, MEASURE_MOST](c, MEASURE_RAW, dst, stays)
    elif which == NDI_MEASURE_SUM:
        _words[C, MEASURE_SUM](c, MEASURE_RAW, dst, stays)
    elif which == NDI_MEASURE_MEAN:
        _words[C, MEASURE_SUM](c, MEASURE_OVER_COUNT, dst, stays)
    else:
        c.fold[MEASURE_SUM](0, 0)
        _words[C, MEASURE_SQUARES](c, MEASURE_ROOT if which == NDI_MEASURE_DEVIATION else MEASURE_OVER_COUNT, dst, stays)
    return result.mint()


def ndi_measure_call[DEVICE: Bool](r: NdiRequest, which: Int, where: String) raises -> Int:
    """One measurement (NDI_MEASURE_SUM ..) on the library's column."""
    comptime if DEVICE:
        return _measured[NdiMeasureDevice](r, which, where)
    else:
        return _measured[NdiMeasureHost](r, which, where)
