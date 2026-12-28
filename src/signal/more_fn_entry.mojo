# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF scipy.signal's CONVOLUTIONS BY TRANSFORM, WINDOWS, PEAKS, RESAMPLING, CHIRP TRANSFORMS, LINEAR
SYSTEMS AND SEQUENCES (lane w752b, 2026-12-23): the table "mojolearn.signal.more.v1", one Python-free
`NativeDescriptorCall` per column (`signal_more_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU).
core/schema/functions/signal_more.json and signal_window_functions.json describe the public functions.

THE REQUEST: signal/more_request.mojo. THE RESULT: a RESULT this entry mints.

WHERE EACH IS SERVED: signal/spectral_fn.mojo (fftconvolve, oaconvolve, hilbert, hilbert2, envelope, resample, czt,
zoom_fft), signal/peaks_fn.mojo, signal/lti_fn.mojo, signal/table_windows.mojo, signal/dft64.mojo (minimum_phase); the
small ones here: deconvolve, sepfir2d, the windows of two parameters, check_COLA, check_NOLA, wiener, unit_impulse,
max_len_seq.

DECONVOLVE divides polynomials: quotient term n is a chain over the terms before it, which is the simulation of the
divisor's own recurrence driven by the signal (signal/lti_fn.mojo, its blocks on the column); the remainder is a sum a
term.
SEPFIR2D is two passes of the smoothers' line cell with mirrored edges, the rows' and then the columns'.
MAX_LEN_SEQ. Bit n is the register's first bit after n steps, by the binary powers of the step over the integers modulo 2:
every bit on its own, the same integers on every column.

ON THE HOST, on every column: the admission, and a design's own numbers (a sequence's step). CARE: once
per call. No state."""
from max.gpu.host import DeviceBuffer
from core.d64_words import dv, dw
from core.device_lent import LentAnswers, on_device_array  # lane w890: an array lent on the device
from core.fn_entry_kit import (
    FN_F32, FN_F64, FN_I32, FN_I64, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text, fn_text,
)
from core.member_dtypes import MEMBER_BOOL, MEMBER_I8
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from signal.design import window_check
from signal.dft64 import minimum_phase_taps
from signal.filter_forms import StateForm
from signal.lti_fn import (
    Simulation, Steps, respond, respond_frequencies, respond_steps, simulate_input, simulate_steps, to_discrete,
)
from signal.more_cells import (
    CMP_GREATER, CMP_LESS, MC_IMPULSE, MC_NOISE, MC_REGISTER_BIT, MC_REMAINDER, MC_WIENER, MC_WINDOW, NOISE_RUN,
)
from signal.more_request import (
    MO_ADDRESSES, MO_FLOATS, MO_INTS, mo_array, mo_lent, mo_list, mo_numbers, mo_one, mo_whole, mo_whole_list,
    mo_window, mo_window_form, mo_word,
)
from signal.peaks_fn import extremes, peaks_found, prominences_of, widths_of
from signal.result_put import put_i64, put_vector
from signal.samples_cells import EDGE_SYMMETRIC, SA_SAVGOL
from signal.samples_fn_entry import samples_here, samples_of
from signal.samples_run import (
    SampleTables, samples_down, samples_list, samples_on, samples_room, samples_run, samples_words, window_table,
)
from signal.sampled_run import overlap_holds
from signal.spectral_fn import chirp_z, convolve_spectra, envelope_signal, hilbert_plane, hilbert_signal, resample_signal, zoomed
from signal.table_windows import TW_CHEBYSHEV, TW_COSINE, TW_KAISER_DERIVED, TW_TAYLOR, table_window
from signal.windows import WIN_BOXCAR, WIN_EXPONENTIAL, WIN_GENERAL_HAMMING, WinSpec
from signal.device.sig_device import _SIG_DEVCTX_SLOT
from x_fft.device.fft_device import _FFT_DEVCTX_SLOT

comptime MO_ABI = "mojolearn.signal.more.v1"
comptime MO_OPERATION_COUNT = 55
comptime MO_OPERATIONS = "0 fftconvolve -;1 oaconvolve -;2 deconvolve -;3 sepfir2d -;4 minimum_phase -;5 check_COLA -;6 check_NOLA -;7 find_peaks -;8 peak_prominences -;9 peak_widths -;10 argrelextrema -;11 argrelmin -;12 argrelmax -;13 wiener -;14 hilbert -;15 hilbert2 -;16 envelope -;17 resample -;18 czt -;19 zoom_fft -;20 unit_impulse -;21 max_len_seq -;22 lsim -;23 impulse -;24 step -;25 dlsim -;26 dimpulse -;27 dstep -;28 freqresp -;29 bode -;30 cont2discrete -;31 boxcar -;32 triang -;33 parzen -;34 bohman -;35 blackman -;36 nuttall -;37 blackmanharris -;38 flattop -;39 bartlett -;40 hann -;41 barthann -;42 hamming -;43 cosine -;44 kaiser -;45 gaussian -;46 general_gaussian -;47 tukey -;48 exponential -;49 lanczos -;50 general_hamming -;51 general_cosine -;52 taylor -;53 chebwin -;54 kaiser_bessel_derived -"

comptime MO_FFTCONVOLVE = 0
comptime MO_OACONVOLVE = 1
comptime MO_DECONVOLVE = 2
comptime MO_SEPFIR2D = 3
comptime MO_MINIMUM_PHASE = 4
comptime MO_CHECK_COLA = 5
comptime MO_CHECK_NOLA = 6
comptime MO_FIND_PEAKS = 7
comptime MO_PROMINENCES = 8
comptime MO_WIDTHS = 9
comptime MO_ARGRELEXTREMA = 10
comptime MO_ARGRELMAX = 12
comptime MO_WIENER = 13
comptime MO_HILBERT = 14
comptime MO_HILBERT2 = 15
comptime MO_ENVELOPE = 16
comptime MO_RESAMPLE = 17
comptime MO_CZT = 18
comptime MO_ZOOM_FFT = 19
comptime MO_UNIT_IMPULSE = 20
comptime MO_MAX_LEN_SEQ = 21
comptime MO_LSIM = 22
comptime MO_IMPULSE = 23
comptime MO_STEP = 24
comptime MO_DLSIM = 25
comptime MO_DIMPULSE = 26
comptime MO_DSTEP = 27
comptime MO_FREQRESP = 28
comptime MO_BODE = 29
comptime MO_CONT2DISCRETE = 30
#: a window of signal/windows.mojo's code c is operation 30 + c; the four of signal/table_windows.mojo follow
comptime MO_WINDOWS = 30
comptime MO_TABLE_WINDOWS = 50


def _none() -> List[UInt64]:
    return List[UInt64]()


# ---------------------------------------------------------------- deconvolve, sepfir2d, minimum_phase


def _deconvolve[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Arrays 0 signal, 1 divisor. A signal on the device is read there, and both answers stay there."""
    var sx = mo_array(a, q, 0)
    var there = on_device_array(sx)
    var signal_shape = fn_shape_text(sx.dims)
    if sx.rank() > 1 or sx.count() == 0:
        raise Error("ValueError: Parameter signal must be non-empty 1d array, but its shape is " + signal_shape + "!")
    var dx = mo_array(a, q, 1)
    if dx.rank() > 1 or dx.count() == 0:
        raise Error("ValueError: Parameter divisor must be non-empty 1d array, but its shape is "
            + fn_shape_text(dx.dims) + "!")
    var den = mo_numbers(dx, String("divisor"))
    var n = sx.count()
    var d = len(den)
    var names: List[String] = [String("quotient"), String("remainder")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var out = FnResult(names^, dtypes^)
    var count = max(n - d + 1, 0)
    var signal_words = samples_here(sx, there)
    var quot = List[UInt64]()
    # a GPU's run (lane w910a: the signal went up twice, and the quotient down and up again): the signal's words go up once,
    # and the quotient stays there for the remainder beside its one download
    var held = List[DeviceBuffer[DType.uint64]](capacity=2)
    comptime if DEVICE:
        held.append(samples_on(sx.address, n, sx.dtype, there, signal_words))
    var stay = LentAnswers(there)
    var dst = stay.alloc(out, 0, [count])
    if count > 0:
        if den[0] == 0.0:
            raise Error("ValueError: BUG: filter coefficient a[0] == 0 not supported yet")
        # the divisor's recurrence: the state is the last d - 1 quotient terms
        var order = max(d - 1, 1)
        var s = StateForm(order, 1, 1)
        for j in range(d - 1):  # small-loop(the divisor's terms)
            s.a[j] = -den[j + 1] / den[0]
            s.c[j] = s.a[j]
            if j > 0:
                s.a[j * order + j - 1] = Float64(1)
        s.b[0] = 1.0 / den[0]
        s.d[0] = s.b[0]
        var u = List[UInt64]()
        var step = Steps(s.a.copy(), s.b.copy(), List[Float64](length=order, fill=Float64(0)))
        comptime if DEVICE:
            if not there:
                held.append(samples_room(count))  # (the quotient's room, made before an address of `held` is taken)
            var run = Simulation[DEVICE](s, step, u^, List[Float64](length=order, fill=Float64(0)), count,
                                         Int(held[0].unsafe_ptr()), FN_F64)
            if there:
                run.read_into(dst, 0, True)
            else:
                run.read_into(Int(held[1].unsafe_ptr()), 0, True)
                samples_down(held[1], dst)
        else:
            u.reserve(count)
            for i in range(count):  # small-loop(a copy of the driven terms)
                u.append(signal_words[i])
            var run = Simulation[DEVICE](s, step, u^, List[Float64](length=order, fill=Float64(0)), count)
            run.read_into(dst)
            quot = samples_words[DType.float64](dst, count)
    var words = List[UInt64](capacity=d)
    for j in range(d):  # small-loop(the divisor's terms)
        words.append(dw(den[j]))
    var q2: List[Int64] = [Int64(d), Int64(count)]
    var t = SampleTables(signal_words^, quot^, words^, q2^)
    comptime if DEVICE:
        t.lend_a(Int(held[0].unsafe_ptr()), n, FN_F64)
        if count > 0:
            t.lend_b(dst if there else Int(held[1].unsafe_ptr()), count, FN_F64)
        t.there = there
    samples_run[MC_REMAINDER, DType.uint64, 1, DEVICE](t, n, 8 * d, stay.alloc(out, 1, [n]))
    _ = held^  # read by the runs above, which have waited
    stay.give(out)
    return out^


def _sepfir2d[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Arrays 0 input, 1 hrow, 2 hcol."""
    var x = mo_array(a, q, 0)
    var there = on_device_array(x)
    if x.rank() != 2:
        raise Error("ValueError: mojolearn.signal.sepfir2d: input must be 2-D, got shape " + fn_shape_text(x.dims))
    var hrow = mo_numbers(mo_array(a, q, 1), String("hrow"))
    var hcol = mo_numbers(mo_array(a, q, 2), String("hcol"))
    if len(hrow) % 2 != 1 or len(hcol) % 2 != 1:
        raise Error("ValueError: hrow and hcol must be odd length")
    var rows = x.dims[0]
    var cols = x.dims[1]
    var single = x.dtype == FN_F32
    var out = mo_one(String("out"), FN_F32 if single else FN_F64)
    var stay = LentAnswers(there)
    var dst = stay.alloc(out, 0, x.dims)
    if rows * cols == 0:
        return out^
    # beyond an edge scipy's filter reads the edge sample again: x(-1) = x(0)
    var row_words: List[Int64] = [Int64(cols), 1, Int64(len(hrow)), Int64(EDGE_SYMMETRIC)]
    var col_words: List[Int64] = [Int64(rows), Int64(cols), Int64(len(hcol)), Int64(EDGE_SYMMETRIC)]
    var middle = List[UInt64]()
    var between = 0
    if there:
        # lane w890: x read where it lies, the filtered rows kept there for the columns
        var t = SampleTables(_none(), window_table(hrow), _none(), row_words^)
        t.lend_a(x.address, rows * cols, x.dtype)
        t.there = True
        between = stay.room(2 * rows * cols)
        samples_run[SA_SAVGOL, DType.uint64, 1, DEVICE](t, rows * cols, 8 * len(hrow), between)
    else:
        var t = SampleTables(samples_of(x), window_table(hrow), _none(), row_words^)
        middle = samples_list[SA_SAVGOL, 1, DEVICE](t, rows * cols, 8 * len(hrow))
    var t2 = SampleTables(middle^, window_table(hcol), _none(), col_words^)
    if there:
        t2.lend_a(between, rows * cols, FN_F64)
        t2.there = True
    if single:
        samples_run[SA_SAVGOL, DType.uint32, 1, DEVICE](t2, rows * cols, 8 * len(hcol), dst)
    else:
        samples_run[SA_SAVGOL, DType.uint64, 1, DEVICE](t2, rows * cols, 8 * len(hcol), dst)
    stay.give(out)
    return out^


def _minimum_phase[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Array 0 h; words 0 method (0 homomorphic, 1 hilbert), 1 n_fft given, 2 n_fft, 3 half."""
    var hx = mo_array(a, q, 0)
    if hx.rank() != 1:
        raise Error("ValueError: h must be 1-D and at least 2 samples long")
    var h = mo_numbers(hx, String("h"))
    var length = 0
    if mo_word(q, 1) != 0:
        length = mo_word(q, 2)
        if length < max(len(h), 1):
            raise Error("ValueError: n_fft must be at least len(h)==" + String(len(h)))
    var asymmetric = False
    var taps = minimum_phase_taps[DEVICE](h, mo_word(q, 0) == 1, length, mo_word(q, 3) != 0, asymmetric)
    var out = mo_one(String("h_minimum"), FN_F64)
    if asymmetric:
        out.notice(2, String("h does not appear to by symmetric, conversion may fail"))
    put_vector(out, 0, taps)
    return out^


# ---------------------------------------------------------------- the windows


def _window_of[DEVICE: Bool](code: Int, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """The window of a code: words 0 M, 1 sym, 2 center given; floats 0, 1 its parameters."""
    var length = mo_word(q, 0)
    var sym = mo_word(q, 1) != 0
    var count = 2 if code == WIN_EXPONENTIAL else 1
    var spec = WinSpec(code, f[unsafe_offset=0], f[unsafe_offset=1], count, code == WIN_EXPONENTIAL and mo_word(q, 2) == 0)
    window_check(spec, length, sym)
    var out = mo_one(String("w"), FN_F64)
    var words: List[Int64] = [Int64(code), Int64(count), Int64(1 if spec.center_none else 0), Int64(length),
                              Int64(1 if sym else 0)]
    var t = SampleTables(_none(), _none(), [dw(f[unsafe_offset=0]), dw(f[unsafe_offset=1])], words^)
    samples_run[MC_WINDOW, DType.uint64, 1, DEVICE](t, length, 200, out.alloc(0, [length]))
    return out^


def _table_window_of[DEVICE: Bool](kind: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """general_cosine (list 0 a), taylor (floats 0 nbar, 1 sll; word 2 norm), chebwin (float 0 at),
    kaiser_bessel_derived (float 0 beta); words 0 M, 1 sym."""
    var given: List[Float64]
    if kind == TW_COSINE:
        given = mo_list(a, q, 0)
    elif kind == TW_TAYLOR:
        given = [f[unsafe_offset=0], f[unsafe_offset=1], Float64(1 if mo_word(q, 2) != 0 else 0)]
    else:
        given = [f[unsafe_offset=0]]
    var out = mo_one(String("w"), FN_F64)
    if kind == TW_CHEBYSHEV and abs(f[unsafe_offset=0]) < 45.0:
        out.notice(1, String("This window is not suitable for spectral analysis for attenuation values lower than about "
            + "45dB because the equivalent noise bandwidth of a Chebyshev window does not grow monotonically with "
            + "increasing sidelobe attenuation when the attenuation is smaller than about 45 dB."))
    put_vector(out, 0, table_window[DEVICE](kind, mo_word(q, 0), mo_word(q, 1) != 0, given))
    return out^


def _overlap_check[DEVICE: Bool](cola: Bool, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """check_COLA, check_NOLA: the window; words 0 nperseg, 1 noverlap; float 0 tol (signal/sampled_run.mojo)."""
    var nperseg = mo_word(q, 0)
    var noverlap = mo_word(q, 1)
    if nperseg < 1:
        raise Error("ValueError: nperseg must be a positive integer")
    if noverlap >= nperseg:
        raise Error("ValueError: noverlap must be less than nperseg" + ("." if cola else ""))
    if noverlap < 0:
        raise Error("ValueError: noverlap must be a nonnegative integer")
    var win = mo_window[DEVICE](a, q, f, nperseg, False, String("check_COLA") if cola else String("check_NOLA"))
    if mo_window_form(q) == 0:
        raise Error("ValueError: window must be 1-D")
    if len(win) != nperseg:
        raise Error("ValueError: window must have length of nperseg")
    var holds = overlap_holds[DEVICE](cola, win, nperseg - noverlap, f[unsafe_offset=0])
    var out = mo_one(String("result"), MEMBER_BOOL)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=out.alloc(0, List[Int]()))[unsafe_offset=0] = UInt8(1 if holds else 0)
    return out^


# ---------------------------------------------------------------- the Wiener filter


def _wiener[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """Array 0 im; list 0 mysize (none: 3); word 0 noise given; float 0 noise."""
    var x = mo_array(a, q, 0)
    var there = on_device_array(x)
    var dims = x.dims.copy()
    if len(dims) == 0:
        dims.append(1)
    var nd = len(dims)
    var given = mo_whole_list(a, q, 0, String("mysize"))
    if len(given) == 0:
        given.append(3)
    if len(given) != 1 and len(given) != nd:
        raise Error("ValueError: mojolearn.signal.wiener: mysize must hold one size, or one an axis, got "
            + String(len(given)) + " for " + String(nd) + " axes")
    var size = 1
    var words: List[Int64] = [Int64(nd), 0]
    for d in range(nd):  # small-loop(the array's axes)
        words.append(Int64(dims[d]))
    for d in range(nd):  # small-loop(the array's axes)
        var w = given[d if len(given) > 1 else 0]
        if w < 1:
            raise Error("ValueError: mojolearn.signal.wiener: mysize must be positive, got " + String(w))
        size *= w
        words.append(Int64(w))
    var total = x.count()
    words[1] = Int64(size)
    words.append(Int64(total))
    var single = x.dtype == FN_F32
    var out = mo_one(String("out"), FN_F32 if single else FN_F64)
    var stay = LentAnswers(there)
    var dst = stay.alloc(out, 0, x.dims)
    if total == 0:
        return out^
    var noise = f[unsafe_offset=0]
    var t = SampleTables(samples_here(x, there), _none(), _none(), words^, True)
    if there:
        t.lend_a(x.address, total, x.dtype)
    var work = 12 * size
    if mo_word(q, 0) == 0:
        # the mean of the local variances: a sum a run of points, then the runs in order (the sums, one word a run, come
        # to the host on every call: the noise is a number the last launch is given)
        var runs = (total + NOISE_RUN - 1) // NOISE_RUN
        var sums = samples_list[MC_NOISE, 1, DEVICE](t, runs, NOISE_RUN * work)
        noise = Float64(0)
        for r in range(runs):  # driver-loop: over the runs of points
            noise += dv(sums[r])
        noise = noise / Float64(total)
    t.c = [dw(noise)]
    t.there = there
    if single:
        samples_run[MC_WIENER, DType.uint32, 1, DEVICE](t, total, work, dst)
    else:
        samples_run[MC_WIENER, DType.uint64, 1, DEVICE](t, total, work, dst)
    stay.give(out)
    return out^


# ---------------------------------------------------------------- the sequences


def _unit_impulse[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """List 0 shape, list 1 idx; words 0 idx's form (0 None, 1 the text 'mid', 2 a list, 3 one number, float 0), 1 the
    dtype's code."""
    var shape = mo_whole_list(a, q, 0, String("shape"))
    var form = mo_word(q, 0)
    var at = mo_whole_list(a, q, 1, String("idx"))
    if form == 1 and fn_text(a[unsafe_offset=11], q[unsafe_offset=65]) != "mid":
        raise Error("ValueError: mojolearn.signal.unit_impulse: idx must be integers, 'mid' or None")
    if form == 3:
        at = [mo_whole(f[unsafe_offset=0], String("idx"))]
        form = 2
    if form == 2 and len(at) != 1 and len(at) != len(shape):
        raise Error("IndexError: mojolearn.signal.unit_impulse: idx must hold one place, or one an axis")
    var place = 0
    var count = 1
    for d in range(len(shape)):  # small-loop(the array's axes)
        var i = 0
        if form == 1:
            i = shape[d] // 2
        elif form == 2:
            i = at[d if len(at) > 1 else 0]
        if i < 0:
            i += shape[d]
        if i < 0 or i >= shape[d]:
            raise Error("IndexError: index " + String(at[d if len(at) > 1 else 0] if form == 2 else i)
                + " is out of bounds for axis " + String(d) + " with size " + String(shape[d]))
        place = place * shape[d] + i
        count *= shape[d]
    var dtype = mo_word(q, 1)
    if dtype != FN_F32 and dtype != FN_F64 and dtype != FN_I32 and dtype != FN_I64:
        raise Error("TypeError: mojolearn.signal.unit_impulse: dtype must be float64, float32, int64 or int32")
    var out = mo_one(String("out"), dtype)
    var dst = out.alloc(0, shape)
    var one = dw(Float64(1)) if dtype == FN_F32 or dtype == FN_F64 else UInt64(1)
    var t = SampleTables(_none(), _none(), [one], [Int64(place)])
    if dtype == FN_F32:
        samples_run[MC_IMPULSE, DType.uint32, 1, DEVICE](t, count, 1, dst)
    elif dtype == FN_F64:
        samples_run[MC_IMPULSE, DType.uint64, 1, DEVICE](t, count, 1, dst)
    elif dtype == FN_I32:
        samples_run[MC_IMPULSE, DType.int32, 1, DEVICE](t, count, 1, dst)
    else:
        samples_run[MC_IMPULSE, DType.int64, 1, DEVICE](t, count, 1, dst)
    return out^


def _default_taps(bits: Int) raises -> List[Int]:
    """SciPy's _mls_taps, the taps of a sequence of the greatest length."""
    var table: List[List[Int]] = [
        [1], [2], [3], [3], [5], [6], [7, 6, 1], [5], [7], [9], [11, 10, 4], [12, 11, 8], [13, 12, 2], [14], [15, 13, 4],
        [14], [11], [18, 17, 14], [17], [19], [21], [18], [23, 22, 17], [22], [25, 24, 20], [26, 25, 22], [25], [27],
        [29, 28, 7], [28], [31, 30, 10],
    ]
    if bits < 2 or bits > 32:
        raise Error("ValueError: nbits must be between 2 and 32 if taps is None")
    return table[bits - 2].copy()


def _max_len_seq[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Lists 0 state, 1 taps; words 0 nbits, 1 length given, 2 length."""
    var bits = mo_word(q, 0)
    var taps: List[Int]
    if a[unsafe_offset=7] == 0:
        taps = _default_taps(bits)
    else:
        taps = mo_whole_list(a, q, 1, String("taps"))
        if bits < 1 or bits > 62:
            raise Error("ValueError: mojolearn.signal.max_len_seq: nbits must be between 1 and 62, got " + String(bits))
        if len(taps) < 1:
            raise Error("ValueError: taps must be non-empty with values between zero and nbits (inclusive)")
    var length = (1 << bits) - 1
    if mo_word(q, 1) != 0:
        length = mo_word(q, 2)
        if length < 0:
            raise Error("ValueError: length must be greater than or equal to 0")
    var start = (UInt64(1) << UInt64(bits)) - UInt64(1)
    if a[unsafe_offset=6] != 0:
        var state = mo_list(a, q, 0)
        if len(state) != bits:
            raise Error("ValueError: state must be a 1-D array of size nbits")
        start = UInt64(0)
        for i in range(bits):  # small-loop(the register's bits)
            if state[i] != 0.0:
                start |= UInt64(1) << UInt64(i)
        if start == UInt64(0):
            raise Error("ValueError: state must not be all zeros")
    # one step: every bit moves down, the last becomes the first and the taps' parity (a tap named twice counts once)
    var feedback = UInt64(1)
    for i in range(len(taps)):  # small-loop(the taps)
        if taps[i] < 0 or taps[i] > bits:
            raise Error("ValueError: taps must be non-empty with values between zero and nbits (inclusive)")
        var again = False
        for j in range(i):  # small-loop(the taps before it)
            again = again or taps[j] == taps[i]
        if not again:
            feedback ^= UInt64(1) << UInt64(taps[i] % bits)
    var step = List[UInt64]()
    for i in range(bits):  # small-loop(the register's bits)
        step.append(feedback if i == bits - 1 else UInt64(1) << UInt64(i + 1))
    var table: List[UInt64] = [start]
    var powers = 0
    while (1 << powers) <= length + bits:  # small-loop(the step's binary powers)
        for i in range(bits):  # small-loop(the register's bits)
            table.append(step[i])
        var twice = List[UInt64]()
        for i in range(bits):  # small-loop(the register's bits)
            var row = UInt64(0)
            for j in range(bits):  # small-loop(the register's bits)
                if (step[i] >> UInt64(j)) & UInt64(1) == UInt64(1):
                    row ^= step[j]
            twice.append(row)
        step = twice^
        powers += 1
    var names: List[String] = [String("seq"), String("state")]
    var dtypes: List[Int] = [MEMBER_I8, MEMBER_I8]
    var out = FnResult(names^, dtypes^)
    var words: List[Int64] = [Int64(bits), Int64(powers), 0]
    var t = SampleTables(table^, _none(), _none(), words^)
    samples_run[MC_REGISTER_BIT, DType.int8, 1, DEVICE](t, length, 4 * bits * powers, out.alloc(0, [length]))
    # the register after the last bit: its bits are the sequence's next ones
    t.q = [Int64(bits), Int64(powers), Int64(length)]
    samples_run[MC_REGISTER_BIT, DType.int8, 1, DEVICE](t, bits, 4 * bits * powers, out.alloc(1, [bits]))
    return out^


# ---------------------------------------------------------------- the dispatch


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation <= MO_OACONVOLVE:
        return convolve_spectra[DEVICE](a, q, f, operation == MO_OACONVOLVE)
    if operation == MO_DECONVOLVE:
        return _deconvolve[DEVICE](a, q)
    if operation == MO_SEPFIR2D:
        return _sepfir2d[DEVICE](a, q)
    if operation == MO_MINIMUM_PHASE:
        return _minimum_phase[DEVICE](a, q)
    if operation <= MO_CHECK_NOLA:
        return _overlap_check[DEVICE](operation == MO_CHECK_COLA, a, q, f)
    if operation == MO_FIND_PEAKS:
        return peaks_found[DEVICE](a, q, f)
    if operation == MO_PROMINENCES:
        return prominences_of[DEVICE](a, q, f)
    if operation == MO_WIDTHS:
        return widths_of[DEVICE](a, q, f)
    if operation <= MO_ARGRELMAX:
        var how = mo_word(q, 0)
        if operation != MO_ARGRELEXTREMA:
            how = CMP_GREATER if operation == MO_ARGRELMAX else CMP_LESS
        return extremes[DEVICE](a, q, how)
    if operation == MO_WIENER:
        return _wiener[DEVICE](a, q, f)
    if operation == MO_HILBERT:
        return hilbert_signal[DEVICE](a, q)
    if operation == MO_HILBERT2:
        return hilbert_plane[DEVICE](a, q, f)
    if operation == MO_ENVELOPE:
        return envelope_signal[DEVICE](a, q)
    if operation == MO_RESAMPLE:
        return resample_signal[DEVICE](a, q, f)
    if operation == MO_CZT:
        return chirp_z[DEVICE](a, q)
    if operation == MO_ZOOM_FFT:
        return zoomed[DEVICE](a, q, f)
    if operation == MO_UNIT_IMPULSE:
        return _unit_impulse[DEVICE](a, q, f)
    if operation == MO_MAX_LEN_SEQ:
        return _max_len_seq[DEVICE](a, q)
    if operation == MO_LSIM:
        return simulate_input[DEVICE](a, q)
    if operation == MO_IMPULSE or operation == MO_STEP:
        return respond[DEVICE](a, q, operation == MO_IMPULSE)
    if operation == MO_DLSIM:
        return simulate_steps[DEVICE](a, q)
    if operation == MO_DIMPULSE or operation == MO_DSTEP:
        return respond_steps[DEVICE](a, q, operation == MO_DIMPULSE)
    if operation == MO_FREQRESP or operation == MO_BODE:
        return respond_frequencies[DEVICE](a, q, operation == MO_BODE)
    if operation == MO_CONT2DISCRETE:
        return to_discrete(a, q, f)
    if operation > MO_TABLE_WINDOWS:
        return _table_window_of[DEVICE](operation - MO_TABLE_WINDOWS, a, q, f)
    if operation >= MO_WINDOWS + WIN_BOXCAR and operation <= MO_WINDOWS + WIN_GENERAL_HAMMING:
        return _window_of[DEVICE](operation - MO_WINDOWS, q, f)
    raise Error("RuntimeError: mojolearn.signal more entry: unknown operation " + String(operation))


def _run_lent[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """`_run` of a call that was lent an array on the device (lane w890). A GPU column's: this family's context and the
    FFT family's, whose passes it runs, are the session's queue (core/session_queue.mojo), so nothing is lent for the call
    (lane w898)."""
    comptime if DEVICE:
        return _run[DEVICE](operation, a, q, f)
    else:
        raise Error("RuntimeError: mojolearn.signal more entry: a device array in the CPU library")


def signal_more_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.signal.more.v1" on the column DEVICE names (module note)."""
    comptime assert MO_TABLE_WINDOWS == MO_WINDOWS + WIN_GENERAL_HAMMING, "signal/more_fn_entry.mojo: window operations"
    comptime assert MO_OPERATION_COUNT == MO_TABLE_WINDOWS + TW_KAISER_DERIVED + 1, "signal/more_fn_entry.mojo: count"
    try:
        if (na != MO_ADDRESSES or np != MO_INTS or nf != MO_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.signal more entry: the request layout differs")
        if operation < 0 or operation >= MO_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.signal more entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        var fields: FnResult
        if mo_lent(q):
            fields = _run_lent[DEVICE](operation, a, q, f)
        else:
            fields = _run[DEVICE](operation, a, q, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
