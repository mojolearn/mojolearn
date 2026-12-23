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
(scipy's rules)."""
from std.builtin.sort import sort

from core.d64_words import dw
from core.fn_entry_kit import FN_F64, FN_I64, FnResult, fn_shape_text
from image.host.ndi_measure_host import NdiMeasureHost
from image.ndi_admit import (
    NDI_FORM_NONE, NDI_FORM_SEQUENCE, NDI_F_OPTION, NDI_F_SCALAR, NDI_LIST_FIRST, NdiRequest, ndi_input,
)
from image.ndi_measure import (
    MEASURE_LEAST, MEASURE_MOMENT, MEASURE_MOST, MEASURE_OVER_COUNT, MEASURE_OVER_SUM, MEASURE_RAW, MEASURE_ROOT,
    MEASURE_SQUARES, MEASURE_SUM, measure_key,
)
from image.ndi_measure_device import NdiMeasureDevice
from image.ndi_measure_plan import NdiMeasure, NdiMeasureColumn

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


def _plan(r: NdiRequest, mut shape: List[Int], where: String) raises -> NdiMeasure:
    """The call's array, labels and groups; `shape`: the index's (none for a number or None)."""
    var x = ndi_input(r, where)
    if x.count() == 0:
        raise Error("ValueError: " + where + ": input is empty, shape " + fn_shape_text(x.dims))
    var labels = r.array(1)
    var form = r.form(NDI_LIST_FIRST)
    if labels.given() and labels.dims != x.dims:
        raise Error("ValueError: " + where + ": labels of shape " + fn_shape_text(labels.dims)
                    + " must have the input's shape " + fn_shape_text(x.dims))
    if form != NDI_FORM_NONE and not labels.given():
        raise Error("ValueError: index without defined labels")
    var strides = List[Int](length=x.rank(), fill=1)
    for a in range(x.rank() - 2, -1, -1):  # small-loop(the array's axes)
        strides[a] = strides[a + 1] * x.dims[a + 1]
    var keys = List[UInt64]()
    var wanted: List[Int32] = [Int32(0)]
    if form != NDI_FORM_NONE:
        var asked: List[Float64] = [r.f[NDI_F_SCALAR]]
        if form == NDI_FORM_SEQUENCE:
            asked = r.items(NDI_LIST_FIRST)
            for a in range(r.q[_Q_INDEX_SHAPE]):  # small-loop(the index's axes)
                shape.append(r.q[_Q_INDEX_SHAPE + 1 + a])
        keys = _distinct(asked)
        wanted = List[Int32](capacity=len(asked))
        for j in range(len(asked)):  # driver-loop: over the labels asked for (a parameter, not data)
            wanted.append(Int32(_find(keys, measure_key(dw(asked[j])))))
    return NdiMeasure(x.address, labels.address, x.dims.copy(), strides^, x.count(),
                      labels.given() and form == NDI_FORM_NONE, keys^, wanted^)


def _distinct(asked: List[Float64]) -> List[UInt64]:
    """The labels' keys, distinct and ascending."""
    var every = List[UInt64](capacity=len(asked))
    for j in range(len(asked)):  # driver-loop: over the labels asked for (a parameter, not data)
        every.append(measure_key(dw(asked[j])))
    var n = len(every)

    def ascending(a: UInt64, b: UInt64) {imm n} -> Bool:
        _ = n
        return a < b

    sort(Span(unsafe_ptr=every.unsafe_ptr(), length=n), ascending)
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


def _one(name: String, dtype: Int) -> FnResult:
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


def _more(shape: List[Int], last: Int) -> List[Int]:
    var found = shape.copy()
    found.append(last)
    return found^


def _words[C: NdiMeasureColumn, KIND: Int](mut c: C, how: Int, dst: Int) raises:
    """One word for each label from one fold."""
    c.fold[KIND](1, 0)
    c.begin(1)
    c.answer(1, how, 0)
    c.finish(dst)


def _measured[C: NdiMeasureColumn](r: NdiRequest, which: Int, where: String) raises -> Int:
    var shape = List[Int]()
    var plan = _plan(r, shape, where)
    var rank = len(plan.dims)
    if which == NDI_MEASURE_EXTREMA:
        var names: List[String] = [String("minimums"), String("maximums"), String("min_positions"),
                                   String("max_positions")]
        var dtypes: List[Int] = [FN_F64, FN_F64, FN_I64, FN_I64]
        var result = FnResult(names^, dtypes^)
        var low = result.alloc(0, shape)
        var high = result.alloc(1, shape)
        var low_at = result.alloc(2, _more(shape, rank))
        var high_at = result.alloc(3, _more(shape, rank))
        var c = C(plan, False)
        _words[C, MEASURE_LEAST](c, MEASURE_RAW, low)
        c.places(1, low_at)
        _words[C, MEASURE_MOST](c, MEASURE_RAW, high)
        c.places(1, high_at)
        return result.mint()
    if which == NDI_MEASURE_MINIMUM_POSITION or which == NDI_MEASURE_MAXIMUM_POSITION:
        var result = _one("out", FN_I64)
        var dst = result.alloc(0, _more(shape, rank))
        var c = C(plan, False)
        if which == NDI_MEASURE_MINIMUM_POSITION:
            c.fold[MEASURE_LEAST](1, 0)
        else:
            c.fold[MEASURE_MOST](1, 0)
        c.places(1, dst)
        return result.mint()
    if which == NDI_MEASURE_HISTOGRAM:
        var bins = r.option(0)
        var low = r.f[NDI_F_OPTION]
        var high = r.f[NDI_F_OPTION + 1]
        if bins < 1:
            raise Error("ValueError: " + where + ": bins must be at least 1, got " + String(bins))
        if not (low < high and high - low < Float64(1.7976931348623157e308)):
            raise Error("ValueError: " + where + ": min must be below max, both finite, got " + String(low) + " and "
                        + String(high))
        if max(len(plan.wanted), plan.groups()) > 2147483647 // bins:
            raise Error("ValueError: " + where + ": " + String(len(plan.wanted)) + " histograms of " + String(bins)
                        + " bins are too many")
        var result = _one("out", FN_I64)
        var dst = result.alloc(0, _more(shape, bins))
        var c = C(plan, False)
        c.histogram(bins, low, high, dst)
        return result.mint()
    var result = _one("out", FN_F64)
    var dst = result.alloc(0, _more(shape, rank) if which == NDI_MEASURE_CENTER else shape)
    var c = C(plan, which == NDI_MEASURE_MEDIAN)
    if which == NDI_MEASURE_MEDIAN:
        c.median(dst)
    elif which == NDI_MEASURE_MINIMUM:
        _words[C, MEASURE_LEAST](c, MEASURE_RAW, dst)
    elif which == NDI_MEASURE_MAXIMUM:
        _words[C, MEASURE_MOST](c, MEASURE_RAW, dst)
    elif which == NDI_MEASURE_SUM:
        _words[C, MEASURE_SUM](c, MEASURE_RAW, dst)
    elif which == NDI_MEASURE_MEAN:
        _words[C, MEASURE_SUM](c, MEASURE_OVER_COUNT, dst)
    else:
        c.fold[MEASURE_SUM](0, 0)
        if which == NDI_MEASURE_CENTER:
            c.begin(rank)
            for a in range(rank):  # driver-loop: over the array's axes
                c.fold[MEASURE_MOMENT](1, a)
                c.answer(1, MEASURE_OVER_SUM, a)
            c.finish(dst)
        else:
            _words[C, MEASURE_SQUARES](c, MEASURE_ROOT if which == NDI_MEASURE_DEVIATION else MEASURE_OVER_COUNT, dst)
    return result.mint()


def ndi_measure_call[DEVICE: Bool](r: NdiRequest, which: Int, where: String) raises -> Int:
    """One measurement (NDI_MEASURE_SUM ..) on the library's column."""
    comptime if DEVICE:
        return _measured[NdiMeasureDevice](r, which, where)
    else:
        return _measured[NdiMeasureHost](r, which, where)
