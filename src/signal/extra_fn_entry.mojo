# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF scipy.signal's REMAINING FUNCTIONS (lane w804, 2026-12-23): the table "mojolearn.signal.extra.v1",
one instance per column, for core/schema/functions/signal_extra.json. The request is signal/more_request.mojo's (arrays 0 ..
5, lists at addresses 6 .. 10, the window's text at 11, words from int 70, floats); each function's words are named where it
reads them.

WHERE EACH IS SERVED: findfreqs and abcd_normalize here, on the column; signal/extra_design.mojo (single filters made of a few
numbers, no array taken, on the host whatever device is given, as their docs say; the points of a transform and a filter of
two dimensions, on the column), signal/dual_window.mojo (a window's dual: on the column), signal/line_run.mojo (spline filters, smoother, ridge peaks,
synchrony: on the column), signal/taps_back.mojo (upfirdn's gradient in its taps: on the column),
signal/lti_fn.mojo (the responses of discrete systems: on the column). CARE: once per call. No state."""
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import (
    FN_C128, FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, field_text, fn_floats, fn_ints, fn_is_integer, fn_shape_text,
    fn_text,
)
from core.fn_words import fn_word_int
from core.member_dtypes import MEMBER_BOOL
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from signal.design_cells import StepArgs
from signal.extra_design import (
    band_stop_order, comb, gammatone_checks, gammatone_sections, gammatone_taps, notch_or_peak, plane_taps, spiral_points,
    zoom_points,
)
from signal.filter_forms import matrix_shaped
from signal.fn_entry import _fft_faster
from signal.form_cells import FC_ROOTS, FC_SPACED, FC_SPAN, FH_COLS, FH_ROOTS, FORM_HEAD, form_roots_words
from signal.form_run import FORM_WORDS, FormRun
from signal.line_run import (
    bell_values, mirror_filter, ridge_peaks, spline_coefficients, spline_smoothed, spline_values, synchronies, whittaker,
)
from signal.lti_fn import respond_steps_frequencies
from signal.device.sig_device import _SIG_DEVCTX_SLOT
from signal.more_request import MO_ADDRESSES, MO_FLOATS, MO_INTS, mo_array, mo_complex, mo_lent, mo_list, mo_one, mo_whole_list, mo_word
from signal.dual_window import closest_dual
from signal.pole_place import place_poles
from signal.result_put import few_on_cpu, put_number, put_vector
from signal.short_fft_fn import SF_FIRST, SF_LAST, short_time
from signal.sig_math import C64
from signal.system_run import line_given, roots_refused
from signal.taps_back import upfirdn_backward

comptime SE_ABI = "mojolearn.signal.extra.v1"
# (lane w823, the merge of lanes w809 and w813, which both took 27 and 28: the short-time operations keep 27 to 42 and the
# two points() of the CZT and ZoomFFT objects, lane w809's, are 43 and 44)
comptime SE_OPERATION_COUNT = 46
comptime SE_OPERATIONS = "0 iirnotch -;1 iirpeak -;2 iircomb -;3 gammatone -;4 findfreqs -;5 band_stop_obj -;6 abcd_normalize -;7 choose_conv_method -;8 czt_points -;9 gauss_spline -;10 vectorstrength -;11 cspline1d -;12 cspline1d_eval -;13 qspline1d -;14 qspline1d_eval -;15 cspline2d -;16 qspline2d -;17 spline_filter -;18 symiirorder1 -;19 symiirorder2 -;20 whittaker_henderson -;21 firwin_2d -;22 dfreqresp -;23 dbode -;24 find_peaks_cwt -;25 place_poles -;26 closest_STFT_dual_window -;27 short_time_fft -;28 stft_from_dual -;29 stft_from_window -;30 stft_from_win_equals_dual -;31 stft_scaled -;32 short_time_stft -;33 short_time_spectrogram -;34 short_time_istft -;35 stft_p_max -;36 stft_k_max -;37 stft_p_num -;38 stft_upper_border_begin -;39 stft_p_range -;40 stft_t -;41 stft_nearest_k_p -;42 stft_extent -;43 czt_apply_points -;44 zoom_fft_apply_points -;45 upfirdn_backward -"
comptime SE_ADDRESSES = 12
comptime SE_INTS = 100
comptime SE_FLOATS = 12

comptime SE_IIRNOTCH = 0
comptime SE_IIRPEAK = 1
comptime SE_IIRCOMB = 2
comptime SE_GAMMATONE = 3
comptime SE_FINDFREQS = 4
comptime SE_BAND_STOP_OBJ = 5
comptime SE_ABCD_NORMALIZE = 6
comptime SE_CHOOSE_CONV_METHOD = 7
comptime SE_CZT_POINTS = 8
comptime SE_GAUSS_SPLINE = 9
comptime SE_VECTORSTRENGTH = 10
comptime SE_CSPLINE1D = 11
comptime SE_CSPLINE1D_EVAL = 12
comptime SE_QSPLINE1D = 13
comptime SE_QSPLINE1D_EVAL = 14
comptime SE_CSPLINE2D = 15
comptime SE_QSPLINE2D = 16
comptime SE_SPLINE_FILTER = 17
comptime SE_SYMIIRORDER1 = 18
comptime SE_SYMIIRORDER2 = 19
comptime SE_WHITTAKER_HENDERSON = 20
comptime SE_FIRWIN_2D = 21
comptime SE_DFREQRESP = 22
comptime SE_DBODE = 23
comptime SE_FIND_PEAKS_CWT = 24
comptime SE_PLACE_POLES = 25
comptime SE_CLOSEST_DUAL = 26
comptime SE_CZT_OBJECT_POINTS = 43  # (27 to 42: signal/short_fft_fn.mojo SF_FIRST .. SF_LAST)
comptime SE_ZOOM_OBJECT_POINTS = 44
comptime SE_UPFIRDN_BACKWARD = 45


def _fs(q: FnIntPtr, f: FnF64Ptr) raises -> Float64:
    """float 0, fs; word 0 whether it was given (None is 2)."""
    if mo_word(q, 0) == 0:
        return 2.0
    if not (f[unsafe_offset=0] > 0.0 and f[unsafe_offset=0] - f[unsafe_offset=0] == 0.0):
        raise Error("ValueError: Sampling frequency fs must be positive and finite, got " + String(f[unsafe_offset=0]))
    return f[unsafe_offset=0]


def _pair(b: List[Float64], a: List[Float64]) raises -> FnResult:
    var names: List[String] = [String("b"), String("a")]
    var made = FnResult(names^, List[Int](length=2, fill=FN_F64))
    put_vector(made, 0, b)
    put_vector(made, 1, a)
    return made^


def _filters(operation: Int, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """floats 0 fs, 1 w0 or freq, 2 Q; words 1 ftype, 2 pass_zero, 3 order given, 4 order, 5 numtaps given, 6 numtaps."""
    var fs = _fs(q, f)
    var a = List[Float64]()
    if operation == SE_IIRNOTCH or operation == SE_IIRPEAK:
        var b = notch_or_peak(f[unsafe_offset=1], f[unsafe_offset=2], fs, operation == SE_IIRPEAK, a)
        return _pair(b, a)
    if operation == SE_IIRCOMB:
        var b = comb(f[unsafe_offset=1], f[unsafe_offset=2], fs, mo_word(q, 1) == 1, mo_word(q, 2) != 0, a)
        return _pair(b, a)
    gammatone_checks(f[unsafe_offset=1], fs)
    if mo_word(q, 1) == 0:
        var order = mo_word(q, 4) if mo_word(q, 3) != 0 else 4
        var numtaps = mo_word(q, 6) if mo_word(q, 5) != 0 else max(Int(fs * 0.015), 15)
        if numtaps < 1:
            raise Error("ValueError: mojolearn.signal.gammatone: numtaps must be positive, got " + String(numtaps))
        return _pair(gammatone_taps(f[unsafe_offset=1], order, numtaps, fs), [1.0])
    var b = gammatone_sections(f[unsafe_offset=1], fs, a)
    var made = _pair(b, a)
    if mo_word(q, 3) != 0:
        made.notice(1, String("order is not used for IIR gammatone filter."))
    if mo_word(q, 5) != 0:
        made.notice(1, String("numtaps is not used for IIR gammatone filter."))
    return made^


def _completed[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """abcd_normalize: arrays 0 .. 3, each may be missing: one that is stands as zeros of the shape the others say. Where one of
    them lies on the device all four answers stay there."""
    var names: List[String] = [String("A"), String("B"), String("C"), String("D")]
    var given = List[Bool](capacity=4)
    var rows = List[Int](length=4, fill=0)
    var cols = List[Int](length=4, fill=0)
    for k in range(4):  # small-loop(the four matrices)
        var x = mo_array(a, q, k)
        given.append(x.given() or x.rank() > 0)
        if given[k]:
            var r = 0
            var c = 0
            matrix_shaped(x, names[k], r, c)
            rows[k] = r
            cols[k] = c
    if not (given[0] or given[1] or given[2]):
        raise Error("ValueError: Dimension n is undefined for parameters A = B = C = None!")
    if not (given[1] or given[3]):
        raise Error("ValueError: Dimension p is undefined for parameters B = D = None!")
    if not (given[2] or given[3]):
        raise Error("ValueError: Dimension q is undefined for parameters C = D = None!")
    var n = rows[0] if rows[0] != 0 else (rows[1] if rows[1] != 0 else cols[2])
    var p = cols[1] if cols[1] != 0 else cols[3]
    var outputs = rows[2] if rows[2] != 0 else rows[3]
    var high: List[Int] = [n, n, outputs, outputs]
    var wide: List[Int] = [n, p, n, p]
    var t = FormRun[DEVICE](FORM_HEAD + (n + outputs) * (n + p), 1)
    var at = FORM_HEAD
    var places = List[Int](capacity=4)
    for k in range(4):  # small-loop(the four matrices)
        places.append(at)
        at += high[k] * wide[k]
        if rows[k] * cols[k] == 0:
            t.run.clear(places[k], high[k] * wide[k])  # (the host's words are 0 as they are)
            continue
        if rows[k] != high[k] or cols[k] != wide[k]:
            raise Error("ValueError: Parameter " + names[k] + " has shape (" + String(rows[k]) + ", " + String(cols[k])
                        + ") but should be (" + String(high[k]) + ", " + String(wide[k]) + ")!")
        t.numbers(places[k], mo_array(a, q, k))
    var made = FnResult(names^, List[Int](length=4, fill=FN_F64))
    for k in range(4):  # small-loop(the four matrices)
        t.answer(made, k, places[k], [high[k], wide[k]], FORM_WORDS)
    t.give(made)
    return made^


def _frequencies_found[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """findfreqs: arrays 0 num, 1 den; words 0 N, 1 kind (0 'ba', 1 'zp')."""
    var above = mo_array(a, q, 0)
    var below = mo_array(a, q, 1)
    var nb = line_given(above, String("num"))
    var na = line_given(below, String("den"))
    var count = mo_word(q, 0)
    if count < 0:
        raise Error("ValueError: Number of samples, " + String(count) + ", must be non-negative.")
    var z = FORM_HEAD
    var p = z + 2 * nb
    var ends = p + 2 * na
    var w = ends + 2
    var longer = max(max(nb, na), 1)
    var num = w + count
    var den = num + 2 * nb
    var room = den + 2 * na
    var of_roots = mo_word(q, 1) != 0
    var t = FormRun[DEVICE](room if of_roots else room + 2 * form_roots_words(longer), max(nb, na))
    t.run.put(FH_COLS, [UInt64(nb), UInt64(na)])
    t.pairs(z if of_roots else num, above)
    t.pairs(p if of_roots else den, below)
    if of_roots:
        t.run.put(FH_ROOTS, [UInt64(nb), UInt64(na)])
    else:
        t.run.run[FC_ROOTS](2, 1000 * longer * longer, StepArgs(num, den, z, p, room, form_roots_words(longer)))
    t.run.run[FC_SPAN](1, 400, StepArgs(z, p, ends))
    t.run.run[FC_SPACED](count, 200 * count, StepArgs(ends, w, count))
    roots_refused(t.head())
    var made = mo_one(String("w"), FN_F64)
    t.answer(made, 0, w, [count], FORM_WORDS)
    t.give(made)
    return made^


def _method_chosen(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """choose_conv_method: what convolve's method='auto' takes for these two, by their shapes and kinds alone, wherever they lie;
    word 0 the mode (0 full, 1 same, 2 valid)."""
    var x = mo_array(a, q, 0)
    var y = mo_array(a, q, 1)
    _ = on_device_array(x)
    _ = on_device_array(y)
    var mode = mo_word(q, 0)
    if x.rank() != y.rank():
        raise Error("ValueError: mojolearn.signal.choose_conv_method: in1 and in2 should have the same dimensionality")
    var exact = fn_is_integer(x.dtype) or fn_is_integer(y.dtype) or (x.dtype == MEMBER_BOOL and y.dtype == MEMBER_BOOL)
    var fast = False
    if x.rank() > 0 and not exact:
        var swap = mode == 2 and x.dims[0] < y.dims[0]
        fast = _fft_faster(y.dims, x.dims, mode) if swap else _fft_faster(x.dims, y.dims, mode)
    var made = FnResult(List[String](), List[Int]())
    made.fields.append(field_text(String("method"), [String("fft") if fast else String("direct")]))
    return made^


def _one_number(x: FnArray, what: String, fname: String) raises -> C64:
    """An array of one number; 1 when it is not given."""
    if x.address == 0:
        return C64(1.0, 0.0)
    var v = mo_complex(x, what)
    if len(v) != 1:
        raise Error("ValueError: mojolearn.signal." + fname + ": " + what + " must be one number, got shape "
                    + fn_shape_text(x.dims))
    return v[0]


def _points[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """The points of a transform. czt_points: arrays 0 w, 1 a; word 0 m. The points() of the CZT and ZoomFFT objects, in the
    words of their calls: 0 m given, 1 m, 4 n; arrays 1 w, 2 a; or list 0 fn, float 0 fs, word 3 endpoint. Int 69 (the
    schema's "device_answers"): the caller keeps the points on the device."""
    var made = mo_one(String("points"), FN_C128)
    var stay = LentAnswers(DEVICE and fn_word_int(q, 69) != 0)
    if operation == SE_CZT_POINTS:
        var who = String("czt_points")
        spiral_points[DEVICE](mo_word(q, 0), _one_number(mo_array(a, q, 0), String("w"), who), a[unsafe_offset=0] != 0,
                              _one_number(mo_array(a, q, 1), String("a"), who), made, stay)
    else:
        var m = mo_word(q, 1) if mo_word(q, 0) != 0 else mo_word(q, 4)
        if operation == SE_CZT_OBJECT_POINTS:
            var who = String("czt_apply_points")
            spiral_points[DEVICE](m, _one_number(mo_array(a, q, 1), String("w"), who), a[unsafe_offset=1] != 0,
                                  _one_number(mo_array(a, q, 2), String("a"), who), made, stay)
        else:
            zoom_points[DEVICE](m, mo_list(a, q, 0), f[unsafe_offset=0], mo_word(q, 3) != 0, made, stay)
    stay.give(made)
    return made^


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation <= SE_GAMMATONE:
        return few_on_cpu(_filters(operation, q, f))
    if operation == SE_FINDFREQS:
        return _frequencies_found[DEVICE](a, q)
    if operation == SE_BAND_STOP_OBJ:
        # floats 0 wp, 1 gpass, 2 gstop; lists 0 passb, 1 stopb; words 0 ind, 1 type
        var made = mo_one(String("n"), FN_F64)
        put_number(made, 0, band_stop_order(f[unsafe_offset=0], mo_word(q, 0), mo_list(a, q, 0), mo_list(a, q, 1), f[unsafe_offset=1], f[unsafe_offset=2],
                                            mo_word(q, 1)))
        return few_on_cpu(made^)
    if operation == SE_ABCD_NORMALIZE:
        return _completed[DEVICE](a, q)
    if operation == SE_CHOOSE_CONV_METHOD:
        return _method_chosen(a, q)
    if operation == SE_CZT_POINTS or operation == SE_CZT_OBJECT_POINTS or operation == SE_ZOOM_OBJECT_POINTS:
        return _points[DEVICE](operation, a, q, f)
    if operation == SE_GAUSS_SPLINE:
        return bell_values[DEVICE](a, q)
    if operation == SE_VECTORSTRENGTH:
        return synchronies[DEVICE](a, q)
    if operation == SE_CSPLINE1D or operation == SE_QSPLINE1D:
        return spline_coefficients[DEVICE](a, q, f, operation == SE_QSPLINE1D, False)
    if operation == SE_CSPLINE1D_EVAL or operation == SE_QSPLINE1D_EVAL:
        return spline_values[DEVICE](a, q, f, operation == SE_QSPLINE1D_EVAL)
    if operation == SE_CSPLINE2D or operation == SE_QSPLINE2D:
        return spline_coefficients[DEVICE](a, q, f, operation == SE_QSPLINE2D, True)
    if operation == SE_SPLINE_FILTER:
        return spline_smoothed[DEVICE](a, q, f)
    if operation == SE_SYMIIRORDER1 or operation == SE_SYMIIRORDER2:
        return mirror_filter[DEVICE](a, q, f, operation == SE_SYMIIRORDER2)
    if operation == SE_WHITTAKER_HENDERSON:
        return whittaker[DEVICE](a, q, f)
    if operation == SE_DFREQRESP or operation == SE_DBODE:
        return respond_steps_frequencies[DEVICE](a, q, operation == SE_DBODE)
    if operation == SE_FIND_PEAKS_CWT:
        return ridge_peaks[DEVICE](a, q, f)
    if operation == SE_PLACE_POLES:
        return place_poles[DEVICE](a, q, f)
    if operation == SE_CLOSEST_DUAL:
        return closest_dual[DEVICE](a, q)
    if operation == SE_UPFIRDN_BACKWARD:
        return upfirdn_backward[DEVICE](a, q)
    if operation >= SF_FIRST:
        return short_time[DEVICE](operation, a, q, f)
    # firwin_2d: lists 0 hsize, 1 fc; float 1 fs (word 0 given, float 0); words 1 circular, 2 pass_zero, 3 scale. Int 69 (the
    # schema's "device_answers"): the caller keeps the taps on the device
    var size = mo_whole_list(a, q, 0, String("hsize"))
    if len(size) != 2:
        raise Error("ValueError: hsize must be a 2-element tuple or list")
    if size[0] < 1 or size[1] < 1:
        raise Error("ValueError: mojolearn.signal.firwin_2d: hsize must be positive")
    var circular = mo_word(q, 1) != 0
    var cutoff = mo_list(a, q, 1)
    if len(cutoff) == 0:
        raise Error("ValueError: Cutoff frequency `fc` must be provided"
                    + (" when `circular` is True" if circular else ""))
    var made = mo_one(String("taps"), FN_F64)
    var stay = LentAnswers(DEVICE and fn_word_int(q, 69) != 0)
    plane_taps[DEVICE](size[0], size[1], fn_text(a[unsafe_offset=11], q[unsafe_offset=65]), cutoff, _fs(q, f), circular, mo_word(q, 2) != 0,
                       mo_word(q, 3) != 0, made, stay)
    stay.give(made)
    return made^


def _run_lent[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """`_run` of a call that was lent an array on the device (lane w890). A GPU column's: the family's context is the
    session's queue (core/session_queue.mojo), so nothing is lent for the call (lane w898)."""
    comptime if DEVICE:
        return _run[DEVICE](operation, a, q, f)
    else:
        raise Error("RuntimeError: mojolearn.signal extra entry: a device array in the CPU library")


def signal_extra_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.signal.extra.v1" on the column DEVICE names (module note)."""
    comptime assert SE_ADDRESSES == MO_ADDRESSES and SE_INTS == MO_INTS and SE_FLOATS == MO_FLOATS, "one request layout"
    comptime assert (SF_FIRST == SE_CLOSEST_DUAL + 1 and SE_CZT_OBJECT_POINTS == SF_LAST + 1
                     and SE_OPERATION_COUNT == SE_UPFIRDN_BACKWARD + 1), "signal/extra_fn_entry.mojo: count"
    try:
        if (na != SE_ADDRESSES or np != SE_INTS or nf != SE_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.signal extra entry: the request layout differs")
        if operation < 0 or operation >= SE_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.signal extra entry: unknown operation " + String(operation))
        var fields: FnResult
        if mo_lent(fn_ints(pp)):
            fields = _run_lent[DEVICE](operation, fn_ints(aa), fn_ints(pp), fn_floats(ff))
        else:
            fields = _run[DEVICE](operation, fn_ints(aa), fn_ints(pp), fn_floats(ff))
        fn_ints(result)[unsafe_offset=0] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
