# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.signal's PEAKS AND EXTREMES (SciPy 1.18.1, _peak_finding.py; lane w752b, 2026-12-23): find_peaks,
peak_prominences, peak_widths, argrelextrema, argrelmin, argrelmax. The samples stay float64.

WHERE THE WORK IS. Everything that walks the samples is a cell of signal/more_cells.mojo, on the device for a device
request: whether a sample begins a peak (its plateau walked to its end), the count of every run of samples and the place
of every peak found, a peak's bases and its width. What is left on the host goes over the PEAKS found, in find_peaks' own
order of conditions: each keeps some of them, and the next reads what is left; a condition not given reads nothing.

THE DISTANCE RULE: from the highest peak down, a peak still kept drops every lower one nearer than the distance. It is
decided in rounds on the library's column (signal/peak_cells.mojo PK_APART: lane w842). TIE ORDER: OURS. SciPy documents "smaller peaks are removed first" and says
nothing of equal ones (its order is that of an unstable sort); here the later of two peaks of one height goes first.

A PLATEAU is SciPy's documented one: a run of equal samples with a lower one on either side is one peak, at its middle
rounded down; a run that reaches an end of the signal is none.

A SIGNAL ON THE DEVICE (lane w910) is read where it lies by every launch; what the host steps read of it, the samples at
the peaks and beside them, is taken by one launch a step (MC_TAKEN), one number a peak. The answers are places whose count
the data decides and what is measured at them: host fields on every column, as the functions that take them read lists.

CARE: once per call; the samples are uploaded once. No state."""
from std.math import ceil
from core.d64_words import dv, dw
from core.device_lent import on_device_array
from core.fn_entry_kit import FN_F64, FN_I64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from signal.line_run import far_enough
from signal.more_cells import (
    FLAG_RUN, MC_BASES, MC_EXTREME_COUNT, MC_EXTREME_PLACE, MC_PEAK_COUNT, MC_PEAK_PLACE, MC_TAKEN, MC_WIDTH,
)
from signal.more_request import mo_array, mo_axis, mo_list, mo_one, mo_whole_list, mo_word
from signal.result_put import put_i64, put_vector
from signal.samples_fn_entry import samples_here
from signal.samples_run import SampleTables, samples_list
from signal.sig_math import m64


def _empty() -> List[UInt64]:
    return List[UInt64]()


def _samples(mut x: FnArray) raises -> SampleTables:
    """x as the tables' a, kept for every run: its words here, or the lent words where they lie."""
    var there = on_device_array(x) and x.count() > 0
    var t = SampleTables(samples_here(x, there), _empty(), _empty(), List[Int64](), True)
    if there:
        t.lend_a(x.address, x.count(), x.dtype)
    return t^


def _taken[DEVICE: Bool](mut t: SampleTables, var places: List[Int64]) raises -> List[Float64]:
    """The samples at the places, of a signal on the device: one launch, one number a place."""
    var count = len(places)
    if count == 0:
        return List[Float64]()
    t.q = places^
    var words = samples_list[MC_TAKEN, 1, DEVICE](t, count, 1)
    var v = List[Float64](capacity=count)
    for i in range(count):  # driver-loop: over the places
        v.append(dv(words[i]))
    return v^


def _tops[DEVICE: Bool](mut t: SampleTables, peaks: List[Int]) raises -> List[Float64]:
    """The samples at the peaks."""
    if t.lent_a:
        var places = List[Int64](capacity=len(peaks))
        for i in range(len(peaks)):  # driver-loop: over the peaks
            places.append(Int64(peaks[i]))
        return _taken[DEVICE](t, places^)
    var tops = List[Float64]()
    for i in range(len(peaks)):  # driver-loop: over the peaks
        tops.append(dv(t.a[peaks[i]]))
    return tops^


# ---------------------------------------------------------------- the places


struct Places(Movable):
    """The places found in order, and what the cell answers there (a peak's last sample)."""
    var first: List[Int]
    var last: List[Int]

    def __init__(out self):
        self.first = List[Int]()
        self.last = List[Int]()


def _find[PEAKS: Bool, DEVICE: Bool](mut t: SampleTables, header: List[Int64], work: Int) raises -> Places:
    """t.a the samples; header: q[0] .. q[5] of the cell."""
    var total = Int(header[0])
    var runs = (total + FLAG_RUN - 1) // FLAG_RUN
    var q = header.copy()
    q.append(Int64(runs))
    q.append(0)
    t.q = q.copy()
    var counts: List[UInt64]
    comptime if PEAKS:
        counts = samples_list[MC_PEAK_COUNT, 1, DEVICE](t, runs, FLAG_RUN * work)
    else:
        counts = samples_list[MC_EXTREME_COUNT, 1, DEVICE](t, runs, FLAG_RUN * work)
    var found = 0
    for r in range(runs):  # driver-loop: over the runs of samples
        q.append(Int64(found))
        found += Int(counts[r])
    t.q = q^
    var made = Places()
    if found == 0:
        return made^
    var pairs: List[UInt64]
    comptime if PEAKS:
        pairs = samples_list[MC_PEAK_PLACE, 2, DEVICE](t, found, FLAG_RUN * work)
    else:
        pairs = samples_list[MC_EXTREME_PLACE, 2, DEVICE](t, found, FLAG_RUN * work)
    for i in range(found):  # driver-loop: over the places found
        made.first.append(Int(pairs[2 * i]))
        made.last.append(Int(pairs[2 * i + 1]))
    return made^


def extremes[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, how: Int) raises -> FnResult:
    """argrelextrema, argrelmin, argrelmax by the comparison `how` (CMP_*): words 1 axis, 2 order, 3 mode (0 clip, 1
    wrap)."""
    var x = mo_array(a, q, 0)
    if mo_word(q, 2) < 1:
        raise Error("ValueError: Order must be an int >= 1")
    if x.rank() < 1:
        raise Error("ValueError: mojolearn.signal: data must have at least one axis")
    var axis = mo_axis(mo_word(q, 1), x.rank())
    var inner = 1
    for d in range(axis + 1, x.rank()):  # driver-loop: over the axes after it
        inner *= x.dims[d]
    var out = mo_one(String("indices"), FN_I64)
    var t = _samples(x)
    var header: List[Int64] = [Int64(x.count()), Int64(x.dims[axis]), Int64(inner), Int64(how),
                               Int64(mo_word(q, 2)), Int64(mo_word(q, 3))]
    var found = _find[False, DEVICE](t, header, 8 * mo_word(q, 2))
    var count = len(found.first)
    # one row an axis, as numpy.nonzero's tuple
    var places = List[Int](length=x.rank() * count, fill=0)
    for i in range(count):  # driver-loop: over the places found
        var rest = found.first[i]
        for d in range(x.rank() - 1, -1, -1):  # driver-loop: over the array's axes
            places[d * count + i] = rest % x.dims[d]
            rest = rest // x.dims[d]
    put_i64(out, 0, places, [x.rank(), count])
    return out^


# ---------------------------------------------------------------- a peak's properties


struct _Prominences(Movable):
    var value: List[Float64]
    var left: List[Int]
    var right: List[Int]

    def __init__(out self):
        self.value = List[Float64]()
        self.left = List[Int]()
        self.right = List[Int]()


def _wlen(given: Bool, value: Float64) raises -> Int:
    if not given:
        return -1
    if not (value > 1.0):
        raise Error("ValueError: `wlen` must be larger than 1, was " + String(value))
    return Int(ceil(value))


def _peaks_check(peaks: List[Int], n: Int) raises:
    for i in range(len(peaks)):  # driver-loop: over the peaks
        if peaks[i] < 0 or peaks[i] >= n:
            raise Error("ValueError: peak " + String(peaks[i]) + " is not a valid index for `x`")


@always_inline
def _sample[TAKEN: Bool](samples: List[UInt64], seen: List[Float64], place: Int, k: Int) -> Float64:
    """The sample at `place`, which is number k of those taken from the device."""
    comptime if TAKEN:
        return seen[k]
    else:
        return dv(samples[place])


def _above_bases[TAKEN: Bool](samples: List[UInt64], seen: List[Float64], peaks: List[Int], bases: List[UInt64],
                              mut made: _Prominences) -> Bool:
    """The bases and the prominence of every peak, into `made`: whether one of them is 0. seen: the peak and its left and
    right base, a peak after the other."""
    var flat = False
    for i in range(len(peaks)):  # driver-loop: over the peaks
        var left = Int(bases[2 * i])
        var right = Int(bases[2 * i + 1])
        made.left.append(left)
        made.right.append(right)
        # the height above the higher of the two bases
        made.value.append(_sample[TAKEN](samples, seen, peaks[i], 3 * i)
                          - max(_sample[TAKEN](samples, seen, left, 3 * i + 1), _sample[TAKEN](samples, seen, right, 3 * i + 2)))
        flat = flat or made.value[i] == 0.0
    return flat


def _prominences[DEVICE: Bool](mut t: SampleTables, n: Int, peaks: List[Int], wlen: Int, mut out: FnResult) raises -> _Prominences:
    var made = _Prominences()
    var count = len(peaks)
    if count == 0:
        return made^
    var q: List[Int64] = [Int64(n), Int64(wlen)]
    for i in range(count):  # driver-loop: over the peaks
        q.append(Int64(peaks[i]))
    t.q = q^
    # a peak's walk is at most the window, or the samples
    var work = 4 * (wlen if wlen >= 2 else max(n // count, 1))
    var bases = samples_list[MC_BASES, 2, DEVICE](t, count, work)
    var flat: Bool
    if t.lent_a:
        var places = List[Int64](capacity=3 * count)
        for i in range(count):  # driver-loop: over the peaks
            places.append(Int64(peaks[i]))
            places.append(Int64(bases[2 * i]))
            places.append(Int64(bases[2 * i + 1]))
        var seen = _taken[DEVICE](t, places^)
        flat = _above_bases[True](t.a, seen, peaks, bases, made)
    else:
        flat = _above_bases[False](t.a, List[Float64](), peaks, bases, made)
    if flat:
        out.notice(1, String("some peaks have a prominence of 0"))
    return made^


struct _Widths(Movable):
    var width: List[Float64]
    var height: List[Float64]
    var left: List[Float64]
    var right: List[Float64]

    def __init__(out self):
        self.width = List[Float64]()
        self.height = List[Float64]()
        self.left = List[Float64]()
        self.right = List[Float64]()


def _lines_at[TAKEN: Bool](samples: List[UInt64], seen: List[Float64], n: Int, peaks: List[Int], rel_height: Float64,
                           p: _Prominences, mut q: List[Int64], mut heights: List[UInt64], mut made: _Widths) raises -> Int:
    """The peaks into q and the height each width is measured at into `heights` and `made`: the samples between all the
    bases. seen: the samples at the peaks."""
    var span = 0
    for i in range(len(peaks)):  # driver-loop: over the peaks
        if not (0 <= p.left[i] and p.left[i] <= peaks[i] and peaks[i] <= p.right[i] and p.right[i] < n):
            raise Error("ValueError: prominence data is invalid for peak " + String(peaks[i]))
        q.append(Int64(peaks[i]))
        made.height.append(_sample[TAKEN](samples, seen, peaks[i], i) - m64(p.value[i], rel_height))
        heights.append(dw(made.height[i]))
        span += p.right[i] - p.left[i]
    return span


def _widths[DEVICE: Bool](mut t: SampleTables, n: Int, peaks: List[Int], rel_height: Float64, p: _Prominences,
                          mut out: FnResult) raises -> _Widths:
    if not (rel_height >= 0.0):
        raise Error("ValueError: `rel_height` must be greater or equal to 0.0")
    var made = _Widths()
    var count = len(peaks)
    if len(p.value) != count or len(p.left) != count or len(p.right) != count:
        raise Error("ValueError: arrays in `prominence_data` must have the same shape as `peaks`")
    if count == 0:
        return made^
    var q: List[Int64] = [Int64(n), Int64(count)]
    var heights = List[UInt64]()
    var span: Int
    if t.lent_a:
        var seen = _tops[DEVICE](t, peaks)
        span = _lines_at[True](t.a, seen, n, peaks, rel_height, p, q, heights, made)
    else:
        span = _lines_at[False](t.a, List[Float64](), n, peaks, rel_height, p, q, heights, made)
    for i in range(count):  # driver-loop: over the peaks
        q.append(Int64(p.left[i]))
    for i in range(count):  # driver-loop: over the peaks
        q.append(Int64(p.right[i]))
    t.q = q^
    t.b = heights^
    var ends = samples_list[MC_WIDTH, 2, DEVICE](t, count, 4 * (span // count) + 40)
    var flat = False
    for i in range(count):  # driver-loop: over the peaks
        made.left.append(dv(ends[2 * i]))
        made.right.append(dv(ends[2 * i + 1]))
        made.width.append(made.right[i] - made.left[i])
        flat = flat or made.width[i] == 0.0
    if flat:
        out.notice(1, String("some peaks have a width of 0"))
    return made^


def _line(mut x: FnArray) raises -> SampleTables:
    if x.rank() != 1:
        raise Error("ValueError: `x` must be a 1-D array")
    return _samples(x)


def prominences_of[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """peak_prominences: list 0 peaks; word 0 wlen given, float 0 wlen."""
    var x = mo_array(a, q, 0)
    var t = _line(x)
    var peaks = mo_whole_list(a, q, 0, String("peaks"))
    var wlen = _wlen(mo_word(q, 0) != 0, f[unsafe_offset=0])
    _peaks_check(peaks, x.count())
    var names: List[String] = [String("prominences"), String("left_bases"), String("right_bases")]
    var dtypes: List[Int] = [FN_F64, FN_I64, FN_I64]
    var out = FnResult(names^, dtypes^)
    var p = _prominences[DEVICE](t, x.count(), peaks, wlen, out)
    put_vector(out, 0, p.value)
    put_i64(out, 1, p.left, [len(p.left)])
    put_i64(out, 2, p.right, [len(p.right)])
    return out^


def widths_of[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """peak_widths: list 0 peaks, lists 1 .. 3 the prominences and the left and right bases; words 0 wlen given, 1 the
    three given; floats 0 wlen, 1 rel_height."""
    var x = mo_array(a, q, 0)
    var t = _line(x)
    var n = x.count()
    var peaks = mo_whole_list(a, q, 0, String("peaks"))
    _peaks_check(peaks, n)
    var names: List[String] = [String("widths"), String("width_heights"), String("left_ips"), String("right_ips")]
    var out = FnResult(names^, List[Int](length=4, fill=FN_F64))
    var p: _Prominences
    if a[unsafe_offset=7] != 0 or a[unsafe_offset=8] != 0 or a[unsafe_offset=9] != 0:
        p = _Prominences()
        p.value = mo_list(a, q, 1)
        p.left = mo_whole_list(a, q, 2, String("left_bases"))
        p.right = mo_whole_list(a, q, 3, String("right_bases"))
    else:
        p = _prominences[DEVICE](t, n, peaks, _wlen(mo_word(q, 0) != 0, f[unsafe_offset=0]), out)
    var w = _widths[DEVICE](t, n, peaks, f[unsafe_offset=1], p, out)
    put_vector(out, 0, w.width)
    put_vector(out, 1, w.height)
    put_vector(out, 2, w.left)
    put_vector(out, 3, w.right)
    return out^


# ---------------------------------------------------------------- find_peaks


struct _Border(Movable):
    """A condition as SciPy takes it: a least value, or a least and a greatest, each one number or one a sample."""
    var values: List[Float64]
    var given: Bool
    var arrays: Bool
    var both: Bool

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, k: Int, n: Int) raises:
        self.values = mo_list(a, q, k)
        self.given = a[unsafe_offset=6 + k] != 0
        var count = len(self.values)
        self.arrays = count > 2
        self.both = count == 2 or count == 2 * n and count > 2
        if self.given and (count == 0 or (self.arrays and count != n and count != 2 * n)):
            raise Error("ValueError: array size of lower interval border must match x")

    def holds(self, value: Float64, peak: Int) -> Bool:
        """An open border is NaN."""
        var n = len(self.values) // (2 if self.both else 1)
        var low = self.values[peak if self.arrays else 0]
        if low == low and not (low <= value):
            return False
        if not self.both:
            return True
        var high = self.values[n + (peak if self.arrays else 0)]
        return high != high or value <= high


def _kept_f(values: List[Float64], keep: List[Bool]) -> List[Float64]:
    var k = List[Float64]()
    for i in range(len(values)):  # driver-loop: over the peaks
        if keep[i]:
            k.append(values[i])
    return k^


def _kept_i(values: List[Int], keep: List[Bool]) -> List[Int]:
    var k = List[Int]()
    for i in range(len(values)):  # driver-loop: over the peaks
        if keep[i]:
            k.append(values[i])
    return k^


def peaks_found[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """find_peaks: lists 0 height, 1 threshold, 2 prominence, 3 width, 4 plateau_size; words 0 distance given, 1 wlen
    given; floats 0 distance, 1 wlen, 2 rel_height. The fields are peaks and the properties of the conditions given."""
    var x = mo_array(a, q, 0)
    var t = _line(x)
    var n = x.count()
    if mo_word(q, 0) != 0 and not (f[unsafe_offset=0] >= 1.0):
        raise Error("ValueError: `distance` must be greater or equal to 1")
    var height = _Border(a, q, 0, n)
    var threshold = _Border(a, q, 1, n)
    var prominence = _Border(a, q, 2, n)
    var width = _Border(a, q, 3, n)
    var plateau = _Border(a, q, 4, n)
    var names: List[String] = [
        String("peaks"), String("plateau_sizes"), String("left_edges"), String("right_edges"), String("peak_heights"),
        String("left_thresholds"), String("right_thresholds"), String("prominences"), String("left_bases"),
        String("right_bases"), String("widths"), String("width_heights"), String("left_ips"), String("right_ips"),
    ]
    var dtypes: List[Int] = [
        FN_I64, FN_I64, FN_I64, FN_I64, FN_F64, FN_F64, FN_F64, FN_F64, FN_I64, FN_I64, FN_F64, FN_F64, FN_F64, FN_F64,
    ]
    var out = FnResult(names^, dtypes^)
    var header: List[Int64] = [Int64(n), 0, 0, 0, 0, 0]
    var found = _find[True, DEVICE](t, header, 6)
    var left = found.first.copy()
    var right = found.last.copy()
    var peaks = List[Int](capacity=len(left))
    for i in range(len(left)):  # driver-loop: over the peaks
        peaks.append((left[i] + right[i]) // 2)
    var tops = List[Float64]()
    if height.given or mo_word(q, 0) != 0:
        tops = _tops[DEVICE](t, peaks)
    var before = List[Float64]()
    var after = List[Float64]()
    if threshold.given and t.lent_a:
        var places = List[Int64](capacity=3 * len(peaks))
        for i in range(len(peaks)):  # driver-loop: over the peaks
            for side in range(-1, 2):  # small-loop(a peak and the sample on either side)
                places.append(Int64(peaks[i] + side))
        var seen = _taken[DEVICE](t, places^)
        for i in range(len(peaks)):  # driver-loop: over the peaks
            before.append(seen[3 * i + 1] - seen[3 * i])
            after.append(seen[3 * i + 1] - seen[3 * i + 2])
    elif threshold.given:
        for i in range(len(peaks)):  # driver-loop: over the peaks
            var top = dv(t.a[peaks[i]])
            before.append(top - dv(t.a[peaks[i] - 1]))
            after.append(top - dv(t.a[peaks[i] + 1]))

    # each condition in SciPy's order, the later ones over the peaks the earlier ones kept
    if plateau.given:
        var keep = List[Bool]()
        for i in range(len(peaks)):  # driver-loop: over the peaks
            keep.append(plateau.holds(Float64(right[i] - left[i] + 1), peaks[i]))
        _narrow(keep, peaks, left, right, tops, before, after)
    if height.given:
        var keep = List[Bool]()
        for i in range(len(peaks)):  # driver-loop: over the peaks
            keep.append(height.holds(tops[i], peaks[i]))
        _narrow(keep, peaks, left, right, tops, before, after)
    if threshold.given:
        var keep = List[Bool]()
        for i in range(len(peaks)):  # driver-loop: over the peaks
            # the least is asked of the smaller side, the greatest of the larger one
            keep.append(threshold.holds(min(before[i], after[i]), peaks[i])
                        and (not threshold.both or threshold.holds(max(before[i], after[i]), peaks[i])))
        _narrow(keep, peaks, left, right, tops, before, after)
    if mo_word(q, 0) != 0:
        _narrow(far_enough[DEVICE](peaks, tops, f[unsafe_offset=0]), peaks, left, right, tops, before, after)
    var p = _Prominences()
    var w = _Widths()
    if prominence.given or width.given:
        p = _prominences[DEVICE](t, n, peaks, _wlen(mo_word(q, 1) != 0, f[unsafe_offset=1]), out)
    if prominence.given:
        var keep = List[Bool]()
        for i in range(len(peaks)):  # driver-loop: over the peaks
            keep.append(prominence.holds(p.value[i], peaks[i]))
        _narrow(keep, peaks, left, right, tops, before, after)
        _narrow_prominences(keep, p)
    if width.given:
        w = _widths[DEVICE](t, n, peaks, f[unsafe_offset=2], p, out)
        var keep = List[Bool]()
        for i in range(len(peaks)):  # driver-loop: over the peaks
            keep.append(width.holds(w.width[i], peaks[i]))
        _narrow(keep, peaks, left, right, tops, before, after)
        _narrow_prominences(keep, p)
        w.width = _kept_f(w.width, keep)
        w.height = _kept_f(w.height, keep)
        w.left = _kept_f(w.left, keep)
        w.right = _kept_f(w.right, keep)
    var count: List[Int] = [len(peaks)]
    put_i64(out, 0, peaks, count)
    if plateau.given:
        var sizes = List[Int]()
        for i in range(len(peaks)):  # driver-loop: over the peaks
            sizes.append(right[i] - left[i] + 1)
        put_i64(out, 1, sizes, count)
        put_i64(out, 2, left, count)
        put_i64(out, 3, right, count)
    if height.given:
        put_vector(out, 4, tops)
    if threshold.given:
        put_vector(out, 5, before)
        put_vector(out, 6, after)
    if prominence.given or width.given:
        put_vector(out, 7, p.value)
        put_i64(out, 8, p.left, count)
        put_i64(out, 9, p.right, count)
    if width.given:
        put_vector(out, 10, w.width)
        put_vector(out, 11, w.height)
        put_vector(out, 12, w.left)
        put_vector(out, 13, w.right)
    return out^


def _narrow(keep: List[Bool], mut peaks: List[Int], mut left: List[Int], mut right: List[Int], mut tops: List[Float64],
            mut before: List[Float64], mut after: List[Float64]):
    peaks = _kept_i(peaks, keep)
    left = _kept_i(left, keep)
    right = _kept_i(right, keep)
    tops = _kept_f(tops, keep)
    before = _kept_f(before, keep)
    after = _kept_f(after, keep)


def _narrow_prominences(keep: List[Bool], mut p: _Prominences):
    p.value = _kept_f(p.value, keep)
    p.left = _kept_i(p.left, keep)
    p.right = _kept_i(p.right, keep)
