# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF scipy.signal's REMAINING FUNCTIONS (lane w804, 2026-12-23): the table "mojolearn.signal.extra.v1",
one instance per column, for core/schema/functions/signal_extra.json. The request is signal/more_request.mojo's (arrays 0 ..
5, lists at addresses 6 .. 10, the window's text at 11, words from int 70, floats); each function's words are named where it
reads them.

WHERE EACH IS SERVED: signal/extra_design.mojo (single filters and small forms: a filter's own few numbers, no array of data,
on the host whatever device is given; the points of a transform and a filter of two dimensions, on the column),
signal/dual_window.mojo (a window's dual: on the column), signal/line_run.mojo (spline filters, smoother, ridge peaks,
synchrony: on the column), signal/taps_back.mojo (upfirdn's gradient in its taps: on the column),
signal/lti_fn.mojo (the responses of discrete systems: on the column). CARE: once per call. No state."""
from core.fn_entry_kit import (
    FN_C128, FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, field_text, fn_floats, fn_ints, fn_is_integer, fn_shape_text,
    fn_text,
)
from core.member_dtypes import MEMBER_BOOL
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from signal.extra_design import (
    GivenMatrix, band_stop_order, comb, gammatone_checks, gammatone_sections, gammatone_taps, notch_or_peak, plane_taps,
    spiral_points, states_completed, zoom_points,
)
from signal.filter_forms import matrix_given
from signal.fn_entry import _fft_faster
from signal.line_run import (
    bell_values, mirror_filter, ridge_peaks, spline_coefficients, spline_smoothed, spline_values, synchronies, whittaker,
)
from signal.lti_fn import respond_steps_frequencies
from signal.device.sig_device import _SIG_DEVCTX_SLOT
from signal.more_request import MO_ADDRESSES, MO_FLOATS, MO_INTS, mo_array, mo_complex, mo_lent, mo_list, mo_one, mo_whole_list, mo_word
from signal.dual_window import closest_dual
from signal.pole_place import place_poles
from signal.poly_math import poly_roots
from signal.result_put import put_f64, put_number, put_vector
from signal.samples_fn_entry import analog_frequencies
from signal.short_fft_fn import SF_FIRST, SF_LAST, short_time
from signal.sig_math import C64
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


def _completed(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """abcd_normalize: arrays 0 .. 3, each may be missing."""
    var m = List[GivenMatrix](capacity=4)
    var given = List[Bool](capacity=4)
    var names: List[String] = [String("A"), String("B"), String("C"), String("D")]
    for k in range(4):  # small-loop(the four matrices)
        var one = GivenMatrix()
        var x = mo_array(a, q, k)
        given.append(x.given() or x.rank() > 0)
        if given[k]:
            var rows = 0
            var cols = 0
            one.values = matrix_given(x, names[k], rows, cols)
            one.rows = rows
            one.cols = cols
        m.append(one^)
    var s = states_completed(m[0], m[1], m[2], m[3], given)
    var made = FnResult(names^, List[Int](length=4, fill=FN_F64))
    put_f64(made, 0, s.a, [s.n, s.n])
    put_f64(made, 1, s.b, [s.n, s.inputs])
    put_f64(made, 2, s.c, [s.outputs, s.n])
    put_f64(made, 3, s.d, [s.outputs, s.inputs])
    return made^


def _method_chosen(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """choose_conv_method: what convolve's method='auto' takes for these two; word 0 the mode (0 full, 1 same, 2 valid)."""
    var x = mo_array(a, q, 0)
    var y = mo_array(a, q, 1)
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
    words of their calls: 0 m given, 1 m, 4 n; arrays 1 w, 2 a; or list 0 fn, float 0 fs, word 3 endpoint."""
    var made = mo_one(String("points"), FN_C128)
    if operation == SE_CZT_POINTS:
        var who = String("czt_points")
        spiral_points[DEVICE](mo_word(q, 0), _one_number(mo_array(a, q, 0), String("w"), who), a[unsafe_offset=0] != 0,
                              _one_number(mo_array(a, q, 1), String("a"), who), made)
    else:
        var m = mo_word(q, 1) if mo_word(q, 0) != 0 else mo_word(q, 4)
        if operation == SE_CZT_OBJECT_POINTS:
            var who = String("czt_apply_points")
            spiral_points[DEVICE](m, _one_number(mo_array(a, q, 1), String("w"), who), a[unsafe_offset=1] != 0,
                                  _one_number(mo_array(a, q, 2), String("a"), who), made)
        else:
            zoom_points[DEVICE](m, mo_list(a, q, 0), f[unsafe_offset=0], mo_word(q, 3) != 0, made)
    return made^


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation <= SE_GAMMATONE:
        return _filters(operation, q, f)
    if operation == SE_FINDFREQS:
        # arrays 0 num, 1 den; words 0 N, 1 kind (0 'ba', 1 'zp')
        var num = mo_complex(mo_array(a, q, 0), String("num"))
        var den = mo_complex(mo_array(a, q, 1), String("den"))
        var count = mo_word(q, 0)
        if count < 0:
            raise Error("ValueError: Number of samples, " + String(count) + ", must be non-negative.")
        if mo_word(q, 1) == 0:
            num = poly_roots(num)
            den = poly_roots(den)
        var made = mo_one(String("w"), FN_F64)
        put_vector(made, 0, analog_frequencies(num, den, count))
        return made^
    if operation == SE_BAND_STOP_OBJ:
        # floats 0 wp, 1 gpass, 2 gstop; lists 0 passb, 1 stopb; words 0 ind, 1 type
        var made = mo_one(String("n"), FN_F64)
        put_number(made, 0, band_stop_order(f[unsafe_offset=0], mo_word(q, 0), mo_list(a, q, 0), mo_list(a, q, 1), f[unsafe_offset=1], f[unsafe_offset=2],
                                            mo_word(q, 1)))
        return made^
    if operation == SE_ABCD_NORMALIZE:
        return _completed(a, q)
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
    # firwin_2d: lists 0 hsize, 1 fc; float 1 fs (word 0 given, float 0); words 1 circular, 2 pass_zero, 3 scale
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
    plane_taps[DEVICE](size[0], size[1], fn_text(a[unsafe_offset=11], q[unsafe_offset=65]), cutoff, _fs(q, f), circular, mo_word(q, 2) != 0,
                       mo_word(q, 3) != 0, made)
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
