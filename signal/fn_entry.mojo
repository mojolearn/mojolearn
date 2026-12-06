# SPDX-License-Identifier: Apache-2.0
"""THE SIGNAL FUNCTIONS' TYPED ENTRY (lane P3-F4 FN-SIGNAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN
the door sequences"): the work bindings/signal_door.mojo `x_signal_prepare` / `x_signal_finish` do around RUN, moved
into core, Python-free, for the 26 public functions of `mojolearn.signal` (WaveletPacket and Pelt are member families
of lane N-SIGSPEC): the refusals in the door's words and order, the coefficient tables (signal/design.mojo, the host
column's units, as the door makes them), the program words (signal/sig_plan.mojo), RUN on the column's signal table
"mojolearn.signal.v1" (operation 0 over the words: signal/host/native_entry.mojo, signal/native_entry.mojo), and the
results the door's PACK makes (frequencies, times, the designs' forms). The plan rules the door already calls are
core's (signal/sig_decide.mojo, signal/design.mojo, signal/windows.mojo, signal/wavelets.mojo): called here, never
copied. The generic C function call reaches this entry through core/function_rows_f4.mojo; the Python door keeps its
own sequence until the Python pass, which switches `x_signal_prepare`'s functions to this entry (with an allocator
that makes the new Arrays) and deletes them.

  0 lfilter  1 sosfilt  2 filtfilt  3 sosfiltfilt  4 upfirdn  5 resample_poly  6 get_window  7 firwin  8 butter
  9 cheby1  10 cheby2  11 lfilter_zi  12 sosfilt_zi  13 welch  14 periodogram  15 stft  16 istft  17 spectrogram
  18 csd  19 dwt  20 idwt  21 wavedec  22 waverec  23 cwt  24 cusum  25 online_changepoint_detection

C FORMS OF PYTHON VALUES (core/schema/functions/signal.json says the same per function):
  - a window: a name as TEXT, with its parameters after commas ("hann", "kaiser,5.0", "tukey,0.25",
    "exponential,None,3.0": Python's (name, *params) tuple), a NUMBER (Kaiser's beta), or the window's values as an
    ARRAY / tuple of numbers (where scipy takes values);
  - complex arrays (stft's Zxx, csd's Pxy, istft's input, the zpk roots) are float32 / float64 with a trailing axis
    of 2 (real, imaginary);
  - wavedec's list of arrays is ONE float32 block, the arrays' C-order elements one after another
    ([cA_n, cD_n, ..., cD_1]), with `lengths` (each array's length along the axis); waverec takes the same block as
    `coeffs` with `coeff_lengths` and `coeff_shape` (cA_n's shape) (SHARED NEED X6: C-only values);
  - a design's output forms are separate results: b, a (output='ba'), z, p, k ('zpk'), sos ('sos').

THE REQUEST (descriptor; borrowed until return):
  addresses (SIGNAL_FN_ADDRESSES): 0 the signal (x, data, Zxx; float32, the call's cast), 1 the second array (csd's
    y, idwt's cD, lfilter / sosfilt's zi; float32), 2 the column's signal table (the route row's companion), 3 the
    output allocator, 4 b / sos / h / coefficients (float64), 5 a (float64), 6 list A (float64 words: Wn, cutoff,
    scales, coeff_lengths), 7 the window's TEXT, 8 the window's values (float64 words), 9 the wavelet's TEXT, 10 list
    B (float64 words: coeff_shape), 11 reserved
  ints (SIGNAL_FN_INTS): 0..8 / 9..17 / 18..26 / 27..35 the shape packs of addresses 0, 1, 4, 5; 36 axis; 37
    padtype (PAD_*; -1 None); 38 padlen (FN_NONE_INT: None); 39 method (filtfilt 0 pad, 1 gust; cwt 0 conv); 40 up;
    41 down; 42 the extension mode (upfirdn / resample_poly 0 constant; the wavelets' SIG_EXT_* codes, 10..14 the
    names refused); 43 Nx / numtaps / N / nperseg (FN_NONE_INT: None); 44 noverlap; 45 nfft; 46 detrend (0 None /
    False, 1 True, 11 constant, 12 linear); 47 return_onesided / input_onesided; 48 scaling (1 density / psd, 0
    spectrum); 49 average (0 mean, 1 median); 50 boundary (stft: -1 None else PAD_*; istft: its truth); 51 padded;
    52 spectrogram mode (0 psd, 1 complex, 2 magnitude, 3 angle, 4 phase); 53 pass_zero (its int / truth, or
    _PZ_LOWPASS .. _PZ_HIGHPASS for the names); 54 scale; 55 fftbins; 56 btype (BT_*); 57 analog; 58 output (IIR_ZPK,
    IIR_BA, IIR_SOS); 59 level (FN_NONE_INT: None); 60 time_axis; 61 freq_axis; 62 precision; 63 the window text's
    bytes; 64 the wavelet text's bytes; 65 list A's count; 66 the window values' count; 67 list B's count; 68 69
    reserved
  floats (SIGNAL_FN_FLOATS): 0 fs (NaN: None), 1 width (NaN: None), 2 rp, 3 rs, 4 cval (NaN: None), 5 the window as
    a number (NaN: None), 6 target, 7 k, 8 sampling_period, 9 lam, 10 alpha, 11 beta, 12 kappa, 13 mu
THE RESULT: 0. The outputs are sized (core/function_output_alloc.mojo), in each function's schema order.

CARE: per call, as the door: the casts the call makes, the coefficient tables (a few words), the program words, ONE
RUN of the column's table (a driver loop over levels / scales inside it, as the door's), the outputs allocated once,
the frequency / time vectors (sig_decide's, the door's). State: none.
"""
from std.math import isnan
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import (
    FnArray, fn_array, fn_numbers, fn_table_call, fn_shape_text, fn_text, FN_NONE_INT, FnIntPtr, FnF64Ptr,
)
from core.function_output_alloc import fn_output_alloc
from core.member_schema_text import schema_parse_float
from core.d64_words import dv
from signal.native_abi import SIGNAL_OP_RUN_WORDS
from signal.wavelets import WaveletFilters, wavelet_order, dwt_max_level, CwtTables, cwt_kind, CWT_MAX_PRECISION
from signal.sig_body import (
    SIG_EXT_ZERO, SIG_EXT_CONSTANT, SIG_EXT_SYMMETRIC, SIG_EXT_REFLECT, SIG_EXT_PERIODIC, SIG_EXT_ANTISYMMETRIC,
    PAD_NONE, PAD_ODD, PAD_EVEN, PAD_CONSTANT, PAD_ZEROS, SIG_DETREND_NONE, SIG_DETREND_CONSTANT, SIG_DETREND_LINEAR,
)
from signal.sig_plan import (
    SIG_WORDS, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT, SIG_OP_UPFIRDN, SIG_OP_WELCH,
    SIG_OP_STFT, SIG_OP_CSD, SIG_OP_ISTFT, SIG_OP_DWT, SIG_OP_IDWT, SIG_OP_CWT, SIG_OP_CUSUM, SIG_OP_BOCPD,
    SIG_STFT_COMPLEX, SIG_STFT_PSD, SIG_OP_DESIGN, DS_WINDOW, DS_FIRWIN, DS_IIR, DS_LFILTER_ZI, DS_SOSFILT_ZI,
)
from signal.windows import (
    WinSpec, window_code, window_params_required, window_params_allowed, WIN_NOT_BUILT, WIN_KAISER, WIN_EXPONENTIAL,
    WIN_BOXCAR,
)
from signal.design import (
    window_values, window_check, firwin_edges, kaiser_atten, kaiser_beta, iir_check, normalize_ba,
    lfilter_zi_design, lfilter_zi_states, sosfilt_zi_design, design_error, FT_BUTTER, FT_CHEBY1, FT_CHEBY2,
)
from signal.design_words import IIR_ZPK, IIR_BA, IIR_SOS, iir_out_words
from signal.sig_decide import (
    sig_output_len, sig_pad_edge, sig_sos_ntaps, sig_resample_identity, sig_resample_plan, sig_seg_nperseg,
    sig_seg_finish, sig_density_scale, sig_stft_scale, sig_stft_geometry, sig_istft_lengths, sig_istft_tables,
    sig_freq_values, sig_segment_times, sig_sample_times, sig_firwin_cut, sig_cwt_plan,
)

comptime SIGNAL_FN_ABI = "mojolearn.signal.functions.v1"
comptime SIGNAL_FN_OPERATION_COUNT = 26
comptime SIGNAL_FN_OPERATIONS = "0 lfilter -;1 sosfilt -;2 filtfilt -;3 sosfiltfilt -;4 upfirdn -;5 resample_poly -;6 get_window -;7 firwin -;8 butter -;9 cheby1 -;10 cheby2 -;11 lfilter_zi -;12 sosfilt_zi -;13 welch -;14 periodogram -;15 stft -;16 istft -;17 spectrogram -;18 csd -;19 dwt -;20 idwt -;21 wavedec -;22 waverec -;23 cwt -;24 cusum -;25 online_changepoint_detection -"
comptime SIGNAL_FN_ADDRESSES = 12
comptime SIGNAL_FN_INTS = 70
comptime SIGNAL_FN_FLOATS = 14

comptime _A_X = 0
comptime _A_Y = 1
comptime _A_TABLE = 2
comptime _A_ALLOC = 3
comptime _A_B = 4
comptime _A_A = 5
comptime _A_LA = 6
comptime _A_WIN_TEXT = 7
comptime _A_WIN_VALUES = 8
comptime _A_WAVELET = 9
comptime _A_LB = 10
comptime _Q_X = 0
comptime _Q_Y = 9
comptime _Q_B = 18
comptime _Q_A = 27
comptime _Q_AXIS = 36
comptime _Q_PADTYPE = 37
comptime _Q_PADLEN = 38
comptime _Q_METHOD = 39
comptime _Q_UP = 40
comptime _Q_DOWN = 41
comptime _Q_EXT = 42
comptime _Q_N = 43
comptime _Q_NOVERLAP = 44
comptime _Q_NFFT = 45
comptime _Q_DETREND = 46
comptime _Q_ONESIDED = 47
comptime _Q_SCALING = 48
comptime _Q_AVERAGE = 49
comptime _Q_BOUNDARY = 50
comptime _Q_PADDED = 51
comptime _Q_SPEC_MODE = 52
comptime _Q_PASS_ZERO = 53
comptime _Q_SCALE = 54
comptime _Q_FFTBINS = 55
comptime _Q_BTYPE = 56
comptime _Q_ANALOG = 57
comptime _Q_OUTPUT = 58
comptime _Q_LEVEL = 59
comptime _Q_TIME_AXIS = 60
comptime _Q_FREQ_AXIS = 61
comptime _Q_PRECISION = 62
comptime _Q_WIN_TEXT = 63
comptime _Q_WAVELET = 64
comptime _Q_NA = 65
comptime _Q_NWIN = 66
comptime _Q_NB = 67
comptime _F_FS = 0
comptime _F_WIDTH = 1
comptime _F_RP = 2
comptime _F_RS = 3
comptime _F_CVAL = 4
comptime _F_WIN = 5
comptime _F_TARGET = 6
comptime _F_K = 7
comptime _F_PERIOD = 8
comptime _F_LAM = 9
comptime _F_ALPHA = 10
comptime _F_BETA = 11
comptime _F_KAPPA = 12
comptime _F_MU = 13

comptime _OP_LFILTER = 0
comptime _OP_SOSFILT = 1
comptime _OP_FILTFILT = 2
comptime _OP_SOSFILTFILT = 3
comptime _OP_UPFIRDN = 4
comptime _OP_RESAMPLE_POLY = 5
comptime _OP_GET_WINDOW = 6
comptime _OP_FIRWIN = 7
comptime _OP_BUTTER = 8
comptime _OP_CHEBY1 = 9
comptime _OP_CHEBY2 = 10
comptime _OP_LFILTER_ZI = 11
comptime _OP_SOSFILT_ZI = 12
comptime _OP_WELCH = 13
comptime _OP_PERIODOGRAM = 14
comptime _OP_STFT = 15
comptime _OP_ISTFT = 16
comptime _OP_SPECTROGRAM = 17
comptime _OP_CSD = 18
comptime _OP_DWT = 19
comptime _OP_IDWT = 20
comptime _OP_WAVEDEC = 21
comptime _OP_WAVEREC = 22
comptime _OP_CWT = 23
comptime _OP_CUSUM = 24
comptime _OP_BOCPD = 25

#: firwin's pass_zero names (the schema's spelling codes; far from any int a caller passes for its truth)
comptime _PZ_LOWPASS = -1000001
comptime _PZ_BANDSTOP = -1000002
comptime _PZ_BANDPASS = -1000003
comptime _PZ_HIGHPASS = -1000004

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


# ---------------------------------------------------------------- the words of one call


struct _Sig(Movable):
    """`_Signal`: the signal's float32 words (the call's cast), its shape, the axis and the line geometry."""
    var address: Int
    var dims: List[Int]
    var axis: Int
    var outer: Int
    var n: Int
    var inner: Int

    def __init__(out self, address: Int, var dims: List[Int], axis: Int):
        self.address = address
        self.dims = dims^
        self.axis = axis
        self.outer = 1
        for i in range(axis):  # small-loop(the axes before the filtered one)
            self.outer *= self.dims[i]
        self.n = self.dims[axis]
        self.inner = 1
        for i in range(axis + 1, len(self.dims)):  # small-loop(the axes after the filtered one)
            self.inner *= self.dims[i]

    def with_axis(self, length: Int) -> List[Int]:
        var s = self.dims.copy()
        s[self.axis] = length
        return s^


def _axis(axis: Int, rank: Int) raises -> Int:
    """`_axis`: numpy's axis normalisation, refused out of bounds."""
    var k = axis + rank if axis < 0 else axis
    if k < 0 or k >= rank:
        raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(rank))
    return k


def _signal(a: FnIntPtr, q: FnIntPtr, slot: Int, shape_slot: Int, fname: String) raises -> _Sig:
    """`_signal`: the array at address `slot` along int `_Q_AXIS`."""
    var x = fn_array(a, q, slot, shape_slot, -1)
    if x.rank() < 1:
        raise Error("ValueError: mojolearn.signal." + fname + ": x must have at least one axis")
    var axis = _axis(q[_Q_AXIS], x.rank())
    return _Sig(x.address, x.dims.copy(), axis)


def _floats(a: FnIntPtr, q: FnIntPtr, slot: Int, shape_slot: Int, what: String, fname: String) raises -> List[Float64]:
    """`_floats`: a coefficient array (float64, the call's cast) as its words; one-dimensional (a scalar is one word)."""
    var x = fn_array(a, q, slot, shape_slot, -1)
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal." + fname + ": " + what + " must be one-dimensional, got shape "
                    + fn_shape_text(x.dims))
    return fn_numbers(x.address, x.count())


def _f32(values: List[Float64]) -> List[Float32]:
    """`_f32`: float64 design words rounded once to float32; at least one word."""
    var out = List[Float32](capacity=max(len(values), 1))
    for i in range(len(values)):  # small-loop(a coefficient table's words)
        out.append(Float32(values[i]))
    if len(out) == 0:
        out.append(Float32(0))
    return out^


def _out(a: FnIntPtr, which: Int, var shape: List[Int]) raises -> Int:
    return fn_output_alloc(a[_A_ALLOC], which, shape)


def _write64(address: Int, values: List[Float64]):
    var dst = _F64P(unsafe_from_address=address)
    for i in range(len(values)):  # small-loop(a design's / a frequency vector's words: the door's PACK)
        dst[i] = values[i]


struct _Job(Movable):
    """The program words of one call and the tables they point at (kept alive across RUN)."""
    var words: List[Int64]
    var tab_b: List[Float32]
    var tab_a: List[Float32]
    var tab_c: List[Float32]
    var tabs: List[List[Float32]]
    var held: List[List[Float32]]

    def __init__(out self):
        self.words = List[Int64]()
        self.tab_b = List[Float32]()
        self.tab_a = List[Float32]()
        self.tab_c = List[Float32]()
        self.tabs = List[List[Float32]]()
        self.held = List[List[Float32]]()


def _filter_job(op: Int, sig: _Sig, y: Int, n_out: Int, nc: Int) -> _Job:
    """`_filter_job`: the words with the signal, the output and the geometry."""
    var job = _Job()
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(op)
    job.words[1] = Int64(sig.address)
    job.words[2] = Int64(y)
    job.words[7] = Int64(sig.outer)
    job.words[8] = Int64(sig.inner)
    job.words[9] = Int64(sig.n)
    job.words[10] = Int64(n_out)
    job.words[11] = Int64(nc)
    return job^


def _set_tables(mut job: _Job, var tb: List[Float32], var ta: List[Float32], var tc: List[Float32]):
    """`_set_tables`: b, a (0 when empty), c (0 when empty)."""
    var has_a = len(ta) > 0
    var has_c = len(tc) > 0
    job.tab_b = tb^
    job.tab_a = ta^
    job.tab_c = tc^
    job.words[3] = Int64(Int(job.tab_b.unsafe_ptr()))
    job.words[4] = Int64(Int(job.tab_a.unsafe_ptr())) if has_a else Int64(0)
    job.words[16] = Int64(Int(job.tab_c.unsafe_ptr())) if has_c else Int64(0)


def _run(a: FnIntPtr, job: _Job) raises:
    """RUN: operation 0 of the column's signal table over the program words."""
    _ = fn_table_call(a[_A_TABLE], SIGNAL_OP_RUN_WORDS, [Int(job.words.unsafe_ptr())], [len(job.words)],
                      List[Float64]())


def _ba(a: FnIntPtr, q: FnIntPtr, fname: String, mut b: List[Float64], mut av: List[Float64], mut lb: Int,
        mut la: Int) raises:
    """`_ba`: b and a 1-D, not empty, a[0] != 0; both divided by a[0] and padded to max(len(a), len(b))."""
    var bv = _floats(a, q, _A_B, _Q_B, "b", fname)
    var aa = _floats(a, q, _A_A, _Q_A, "a", fname)
    if len(bv) == 0 or len(aa) == 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": b and a must not be empty")
    if aa[0] == Float64(0):
        raise Error("ValueError: BUG: filter coefficient a[0] == 0 not supported yet")
    lb = len(bv)
    la = len(aa)
    normalize_ba(bv, aa, b, av)


def _sos(a: FnIntPtr, q: FnIntPtr, mut nsec: Int) raises -> List[Float64]:
    """`_sos` (scipy's _validate_sos)."""
    var s = fn_array(a, q, _A_B, _Q_B, -1)
    if s.rank() == 1 and s.dims[0] == 6:
        nsec = 1
    elif s.rank() == 2 and s.dims[1] == 6:
        nsec = s.dims[0]
    else:
        raise Error("ValueError: sos array must be shape (n_sections, 6), got " + fn_shape_text(s.dims))
    var out = fn_numbers(s.address, 6 * nsec)
    if nsec < 1:
        raise Error("ValueError: sos array must have at least one section")
    for k in range(nsec):  # small-loop(the sections)
        if out[6 * k + 3] != Float64(1):
            raise Error("ValueError: sos[:, 3] should be all ones")
    return out^


def _state_in(a: FnIntPtr, q: FnIntPtr, shape: List[Int], fname: String) raises -> Int:
    """`_state_in`: the zi array (address 1) of exactly `shape`; its address."""
    var zi = fn_array(a, q, _A_Y, _Q_Y, -1)
    var same = zi.rank() == len(shape)
    if same:
        for i in range(len(shape)):  # small-loop(the shape words)
            if zi.dims[i] != shape[i]:
                same = False
    if not same:
        raise Error("ValueError: mojolearn.signal." + fname + ": zi must have shape " + fn_shape_text(shape)
                    + ", got " + fn_shape_text(zi.dims))
    return zi.address


# ---------------------------------------------------------------- windows


def _window_text_spec(text: String, fname: String) raises -> WinSpec:
    """`_window_spec` of a window given as TEXT: its name, then its parameters after commas (Python's (name,
    *params) tuple in its C form; "None" is exponential's center given as None)."""
    var parts = text.split(",")
    var name = String(String(parts[0]).strip())
    var code = window_code(name)
    if code == -1:
        raise Error("ValueError: Unknown window type.")
    if code == WIN_NOT_BUILT:
        raise Error("ValueError: mojolearn.signal." + fname + ": the '" + name + "' window is not available; the "
                    + "windows are boxcar, triang, parzen, bohman, blackman, nuttall, blackmanharris, flattop, "
                    + "bartlett, hann, barthann, hamming, general_hamming, cosine, kaiser, gaussian, "
                    + "general_gaussian, tukey, exponential and lanczos")
    var count = len(parts) - 1
    var need = window_params_required(code)
    if count < need:
        raise Error("ValueError: The '" + name + "' window needs one or more parameters -- pass a tuple.")
    if count > window_params_allowed(code):
        raise Error("TypeError: mojolearn.signal." + fname + ": the '" + name + "' window takes at most "
                    + String(window_params_allowed(code)) + " parameter(s), got " + String(count))
    var p0 = Float64(0)
    var p1 = Float64(0)
    var center_none = False
    if count >= 1:
        var t0 = String(String(parts[1]).strip())
        if code == WIN_EXPONENTIAL and t0 == "None":
            center_none = True
        else:
            p0 = _window_param(t0, fname)
    if count >= 2:
        p1 = _window_param(String(String(parts[2]).strip()), fname)
    return WinSpec(code, p0, p1, count, center_none)


def _window_param(text: String, fname: String) raises -> Float64:
    """One window parameter: Python's float() of its text, refused as the door's `_float`."""
    var parsed = schema_parse_float(text)
    if not parsed.ok:
        raise Error("TypeError: mojolearn.signal." + fname + ": the window parameter must be a real number, got '"
                    + text + "'")
    return parsed.number


struct _Window(Movable):
    """A window value as the call gives it: TEXT (a spec), VALUES, a NUMBER (Kaiser's beta) or None."""
    var kind: Int  # 0 None, 1 spec, 2 values
    var spec: WinSpec
    var values: List[Float64]

    def __init__(out self, kind: Int, spec: WinSpec, var values: List[Float64]):
        self.kind = kind
        self.spec = spec
        self.values = values^


def _window(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, fname: String) raises -> _Window:
    """The window param: its TEXT (a name and parameters), its values (an array / tuple), its number (Kaiser's
    beta: `_window_spec`'s float() branch), or None."""
    var none = WinSpec(WIN_BOXCAR, Float64(0), Float64(0), 0, False)
    if q[_Q_WIN_TEXT] > 0:
        var spec = _window_text_spec(fn_text(a[_A_WIN_TEXT], q[_Q_WIN_TEXT]), fname)
        return _Window(1, spec, List[Float64]())
    if a[_A_WIN_VALUES] != 0:
        return _Window(2, none, fn_numbers(a[_A_WIN_VALUES], q[_Q_NWIN]))
    if isnan(f[_F_WIN]):
        return _Window(0, none, List[Float64]())
    return _Window(1, WinSpec(WIN_KAISER, f[_F_WIN], Float64(0), 1, False), List[Float64]())


def _window_spec_only(w: _Window, fname: String) raises -> WinSpec:
    """A window that must be a spec (get_window, firwin): values are refused as scipy's float() of an array."""
    if w.kind == 2:
        raise Error("ValueError: <class 'numpy.ndarray'> as window type is not supported.")
    if w.kind == 0:
        raise Error("ValueError: <class 'NoneType'> as window type is not supported.")
    return w.spec


# ---------------------------------------------------------------- the filters


def _lfilter(a: FnIntPtr, q: FnIntPtr) raises:
    """`_lfilter`: y (sized 0) and, with zi, zf (sized 1)."""
    var fname = String("lfilter")
    var b = List[Float64]()
    var av = List[Float64]()
    var lb = 0
    var la = 0
    _ba(a, q, fname, b, av, lb, la)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var fir = la == 1
    var nc = lb if fir else len(av)
    var states = nc - 1
    var zi_shape = sig.with_axis(states)
    var zi_given = a[_A_Y] != 0
    var zi_address = 0
    if zi_given:
        if states == 0:
            raise Error("ValueError: mojolearn.signal.lfilter: a filter of one coefficient has no state; pass "
                        + "zi=None")
        zi_address = _state_in(a, q, zi_shape, fname)
    var y = _out(a, 0, sig.dims.copy())
    var job = _filter_job(SIG_OP_FIR if fir else SIG_OP_IIR, sig, y, sig.n, nc)
    var tb = List[Float32]()
    var ta = List[Float32]()
    for i in range(nc):  # small-loop(the coefficients)
        tb.append(Float32(b[i]))
        if not fir:
            ta.append(Float32(av[i]))
    _set_tables(job, tb^, ta^, List[Float32]())
    if zi_given:
        job.words[5] = Int64(zi_address)
        job.words[6] = Int64(_out(a, 1, zi_shape^))
    _run(a, job)


def _sosfilt(a: FnIntPtr, q: FnIntPtr) raises:
    """`_sosfilt`."""
    var fname = String("sosfilt")
    var nsec = 0
    var sos = _sos(a, q, nsec)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var zi_shape = List[Int]()
    zi_shape.append(nsec)
    var per = sig.with_axis(2)
    for i in range(len(per)):  # small-loop(the shape words)
        zi_shape.append(per[i])
    var zi_given = a[_A_Y] != 0
    var zi_address = 0
    if zi_given:
        zi_address = _state_in(a, q, zi_shape, fname)
    var y = _out(a, 0, sig.dims.copy())
    var job = _filter_job(SIG_OP_SOS, sig, y, sig.n, nsec)
    _set_tables(job, _f32(sos), List[Float32](), List[Float32]())
    if zi_given:
        job.words[5] = Int64(zi_address)
        job.words[6] = Int64(_out(a, 1, zi_shape^))
    _run(a, job)


def _edge(q: FnIntPtr, padtype: Int, ntaps: Int, n: Int, fname: String) raises -> Int:
    """`_edge`: padlen read only when padtype is not None; the decision is `sig_pad_edge`."""
    var has_padlen = padtype != PAD_NONE and q[_Q_PADLEN] != FN_NONE_INT
    var given = q[_Q_PADLEN] if has_padlen else 0
    return sig_pad_edge(padtype, has_padlen, given, ntaps, n, fname)


def _padtype(q: FnIntPtr) -> Int:
    return PAD_NONE if q[_Q_PADTYPE] == -1 else q[_Q_PADTYPE]


def _filtfilt(a: FnIntPtr, q: FnIntPtr) raises:
    """`_filtfilt` (method 'pad'; 'gust' refused in the door's words; irlen is not read, as scipy's 'pad')."""
    var fname = String("filtfilt")
    if q[_Q_METHOD] == 1:
        raise Error("ValueError: mojolearn.signal.filtfilt: method='gust' (Gustafsson's initial conditions) is not "
                    + "available; use method='pad'")
    var b = List[Float64]()
    var av = List[Float64]()
    var lb = 0
    var la = 0
    _ba(a, q, fname, b, av, lb, la)
    var padtype = _padtype(q)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var edge = _edge(q, padtype, max(la, lb), sig.n, fname)
    var zi = lfilter_zi_design(b, av)
    var nc = len(av)
    var y = _out(a, 0, sig.dims.copy())
    var job = _filter_job(SIG_OP_FILTFILT, sig, y, sig.n, nc)
    job.words[12] = Int64(edge)
    job.words[13] = Int64(padtype)
    _set_tables(job, _f32(b), _f32(av), _f32(zi))
    _run(a, job)


def _sosfiltfilt(a: FnIntPtr, q: FnIntPtr) raises:
    """`_sosfiltfilt`."""
    var fname = String("sosfiltfilt")
    var nsec = 0
    var sos = _sos(a, q, nsec)
    var padtype = _padtype(q)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var edge = _edge(q, padtype, sig_sos_ntaps(sos, nsec), sig.n, fname)
    var zi = sosfilt_zi_design(sos, nsec)
    var y = _out(a, 0, sig.dims.copy())
    var job = _filter_job(SIG_OP_SOSFILTFILT, sig, y, sig.n, nsec)
    job.words[12] = Int64(edge)
    job.words[13] = Int64(padtype)
    _set_tables(job, _f32(sos), List[Float32](), _f32(zi))
    _run(a, job)


def _constant_mode(q: FnIntPtr, f: FnF64Ptr, fname: String) raises:
    """`_constant_mode`: the 'constant' extension (the schema refuses another spelling) with a zero value only."""
    if not isnan(f[_F_CVAL]) and f[_F_CVAL] != Float64(0):
        raise Error("ValueError: mojolearn.signal." + fname + ": only cval=0 is available")


def _upfirdn(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_upfirdn`."""
    var fname = String("upfirdn")
    var h = _floats(a, q, _A_B, _Q_B, "h", fname)
    if len(h) == 0:
        raise Error("ValueError: h must be 1-D with non-zero length")
    var up = q[_Q_UP]
    var down = q[_Q_DOWN]
    if up < 1 or down < 1:
        raise Error("ValueError: Both up and down must be >= 1")
    _constant_mode(q, f, fname)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var n_out = sig_output_len(len(h), sig.n, up, down)
    var y = _out(a, 0, sig.with_axis(n_out))
    var job = _filter_job(SIG_OP_UPFIRDN, sig, y, n_out, len(h))
    job.words[12] = Int64(up)
    job.words[13] = Int64(down)
    _set_tables(job, _f32(h), List[Float32](), List[Float32]())
    _run(a, job)


def _resample_poly(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_resample_poly`: window values are the FIR itself (scipy: a list or an array); a spec designs it."""
    var fname = String("resample_poly")
    var up = q[_Q_UP]
    var down = q[_Q_DOWN]
    if up < 1 or down < 1:
        raise Error("ValueError: up and down must be >= 1")
    _constant_mode(q, f, fname)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var w = _window(a, q, f, fname)
    var given_fir = w.kind == 2
    var fir = List[Float64]()
    var spec = WinSpec(WIN_BOXCAR, Float64(0), Float64(0), 0, False)
    if not sig_resample_identity(up, down):
        if given_fir:
            fir = w.values.copy()
        else:
            spec = _window_spec_only(w, fname)
    var plan = sig_resample_plan(up, down, sig.n, given_fir, fir, spec, fname)
    var y = _out(a, 0, sig.with_axis(plan.n_out))
    var job = _filter_job(SIG_OP_UPFIRDN, sig, y, plan.n_out, len(plan.h))
    job.words[12] = Int64(plan.up)
    job.words[13] = Int64(plan.down)
    job.words[14] = Int64(plan.r)
    job.words[15] = Int64(plan.pre)
    _set_tables(job, _f32(plan.h), List[Float32](), List[Float32]())
    _run(a, job)


# ---------------------------------------------------------------- the designs (SIG_OP_DESIGN programs on the column)


struct _Design(Movable):
    var words: List[Int64]
    var status: List[Int64]
    var input: List[Float64]
    var out: List[UInt64]

    def __init__(out self):
        self.words = List[Int64]()
        self.status = List[Int64](length=1, fill=Int64(0))
        self.input = List[Float64]()
        self.out = List[UInt64]()


def _design_program(kind: Int, n_out: Int) -> _Design:
    """`_design_program`: the words of a design, its status word."""
    var d = _Design()
    d.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    d.words[0] = Int64(SIG_OP_DESIGN)
    d.words[6] = Int64(Int(d.status.unsafe_ptr()))
    d.words[7] = Int64(1)
    d.words[8] = Int64(1)
    d.words[10] = Int64(n_out)
    d.words[11] = Int64(kind)
    return d^


def _design_window_words(mut d: _Design, spec: WinSpec):
    d.words[12] = Int64(spec.code)
    d.words[13] = Int64(spec.count)
    d.words[14] = Int64(1 if spec.center_none else 0)
    d.words[19] = bitcast[DType.int64](spec.p0)
    d.words[20] = bitcast[DType.int64](spec.p1)


def _design_input(mut d: _Design, var values: List[Float64]):
    d.input = values^
    d.words[1] = Int64(Int(d.input.unsafe_ptr()))
    d.words[9] = Int64(len(d.input))


def _design_run(a: FnIntPtr, d: _Design) raises:
    """RUN of a design, then its status word in scipy's words (`design_error`, the door's PACK)."""
    _ = fn_table_call(a[_A_TABLE], SIGNAL_OP_RUN_WORDS, [Int(d.words.unsafe_ptr())], [len(d.words)], List[Float64]())
    design_error(Int(d.status[0]))


def _get_window(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_get_window`: float64 (Nx,)."""
    var fname = String("get_window")
    var spec = _window_spec_only(_window(a, q, f, fname), fname)
    var nx = q[_Q_N]
    if nx < 1:
        raise Error("ValueError: mojolearn.signal.get_window: Nx must be a positive integer, got " + String(nx))
    var sym = q[_Q_FFTBINS] == 0
    window_check(spec, nx, sym)
    var d = _design_program(DS_WINDOW, nx)
    _design_window_words(d, spec)
    d.words[15] = Int64(1 if sym else 0)
    d.words[2] = Int64(_out(a, 0, [nx]))
    _design_run(a, d)


def _firwin(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_firwin`: float64 (numtaps,)."""
    var fname = String("firwin")
    var numtaps = q[_Q_N]
    var cutoff = fn_numbers(a[_A_LA], q[_Q_NA])
    var fs = Float64(2) if isnan(f[_F_FS]) else f[_F_FS]
    if not (fs > Float64(0)):
        raise Error("ValueError: mojolearn.signal.firwin: fs must be positive")
    var nyq = Float64(0.5) * fs
    var cut = sig_firwin_cut(cutoff, fs)
    var spec: WinSpec
    if not isnan(f[_F_WIDTH]):
        var atten = kaiser_atten(numtaps, f[_F_WIDTH] / nyq)
        spec = WinSpec(WIN_KAISER, kaiser_beta(atten), Float64(0), 1, False)
    else:
        spec = _window_spec_only(_window(a, q, f, fname), fname)
    var pz = q[_Q_PASS_ZERO]
    var pass_zero: Bool
    if pz == _PZ_LOWPASS or pz == _PZ_BANDSTOP:
        if pz == _PZ_LOWPASS and len(cut) != 1:
            raise Error("ValueError: cutoff must have one element if pass_zero==\"lowpass\", got " + String(len(cut)))
        if pz == _PZ_BANDSTOP and len(cut) <= 1:
            raise Error("ValueError: cutoff must have at least two elements if pass_zero==\"bandstop\", got "
                        + String(len(cut)))
        pass_zero = True
    elif pz == _PZ_BANDPASS or pz == _PZ_HIGHPASS:
        if pz == _PZ_HIGHPASS and len(cut) != 1:
            raise Error("ValueError: cutoff must have one element if pass_zero==\"highpass\", got " + String(len(cut)))
        if pz == _PZ_BANDPASS and len(cut) <= 1:
            raise Error("ValueError: cutoff must have at least two elements if pass_zero==\"bandpass\", got "
                        + String(len(cut)))
        pass_zero = False
    else:
        pass_zero = pz != 0
    var edges = firwin_edges(numtaps, cut, pass_zero)
    window_check(spec, numtaps, True)
    var d = _design_program(DS_FIRWIN, numtaps)
    _design_window_words(d, spec)
    d.words[15] = Int64(1 if q[_Q_SCALE] != 0 else 0)
    _design_input(d, edges^)
    d.words[2] = Int64(_out(a, 0, [numtaps]))
    _design_run(a, d)


def _iirfilter(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, ftype: Int) raises:
    """`_iirfilter` (butter, cheby1, cheby2) and `_iir_pack`: output 'ba' -> b (sized 0), a (1); 'zpk' -> z (2),
    p (3) as (re, im) float64 pairs and k (4, a rank-0 float64); 'sos' -> sos (5)."""
    var fname = String("butter") if ftype == FT_BUTTER else (String("cheby1") if ftype == FT_CHEBY1 else String("cheby2"))
    var order = q[_Q_N]
    var wn = fn_numbers(a[_A_LA], q[_Q_NA])
    var rp = f[_F_RP] if ftype == FT_CHEBY1 else Float64(0)
    var rs = f[_F_RS] if ftype == FT_CHEBY2 else Float64(0)
    var btype = q[_Q_BTYPE]
    var analog = q[_Q_ANALOG] != 0
    var form = q[_Q_OUTPUT]
    if analog and form == IIR_SOS:
        raise Error("ValueError: mojolearn.signal." + fname + ": analog=True with output='sos' is not available; use "
                    + "output='zpk' or output='ba'")
    var has_fs = not isnan(f[_F_FS])
    var fs = f[_F_FS] if has_fs else Float64(0)
    var wn_admitted = iir_check(order, wn, rp, rs, btype, analog, ftype, fs, has_fs)
    var count = iir_out_words(order, form)
    var d = _design_program(DS_IIR, count)
    d.words[12] = Int64(order)
    d.words[13] = Int64(btype)
    d.words[14] = Int64(ftype)
    d.words[15] = Int64(1 if analog else 0)
    d.words[19] = bitcast[DType.int64](rp)
    d.words[20] = bitcast[DType.int64](rs)
    d.words[21] = Int64(form)
    _design_input(d, wn_admitted^)
    d.out = List[UInt64](length=count, fill=0)
    d.words[2] = Int64(Int(d.out.unsafe_ptr()))
    _design_run(a, d)
    var w = d.out.copy()
    if form == IIR_ZPK:
        var nz = Int(w[1])
        var np = Int(w[2])
        var z = _F64P(unsafe_from_address=_out(a, 2, [nz, 2]))
        for i in range(2 * nz):  # small-loop(the zeros' words: the door's PACK)
            z[i] = dv(w[4 + i])
        var p = _F64P(unsafe_from_address=_out(a, 3, [np, 2]))
        for i in range(2 * np):  # small-loop(the poles' words)
            p[i] = dv(w[4 + 2 * nz + i])
        var k = _F64P(unsafe_from_address=_out(a, 4, List[Int]()))
        k[0] = dv(w[3])
        return
    if form == IIR_BA:
        var lb = Int(w[1])
        var la = Int(w[2])
        var bb = _F64P(unsafe_from_address=_out(a, 0, [lb]))
        for i in range(lb):  # small-loop(b's words)
            bb[i] = dv(w[3 + i])
        var ab = _F64P(unsafe_from_address=_out(a, 1, [la]))
        for i in range(la):  # small-loop(a's words)
            ab[i] = dv(w[3 + lb + i])
        return
    var nsec = Int(w[1])
    var sos = _F64P(unsafe_from_address=_out(a, 5, [nsec, 6]))
    for i in range(6 * nsec):  # small-loop(the sections' words)
        sos[i] = dv(w[2 + i])


def _lfilter_zi(a: FnIntPtr, q: FnIntPtr) raises:
    """`_lfilter_zi`: float64 (max(len(a), len(b)) - 1,)."""
    var fname = String("lfilter_zi")
    var b = _floats(a, q, _A_B, _Q_B, "b", fname)
    var av = _floats(a, q, _A_A, _Q_A, "a", fname)
    var big_l = lfilter_zi_states(b, av)
    if big_l == 0:
        raise Error("ValueError: mojolearn.signal.lfilter_zi: a filter whose b and a have one coefficient has no "
                    + "state")
    var x = List[Float64](capacity=len(b) + len(av))
    for i in range(len(b)):  # small-loop(b: the program's input words)
        x.append(b[i])
    for i in range(len(av)):  # small-loop(a)
        x.append(av[i])
    var d = _design_program(DS_LFILTER_ZI, big_l)
    d.words[12] = Int64(len(b))
    d.words[13] = Int64(len(av))
    _design_input(d, x^)
    d.words[2] = Int64(_out(a, 0, [big_l]))
    _design_run(a, d)


def _sosfilt_zi(a: FnIntPtr, q: FnIntPtr) raises:
    """`_sosfilt_zi`: float64 (n_sections, 2)."""
    var nsec = 0
    var sos = _sos(a, q, nsec)
    if nsec < 1:
        raise Error("ValueError: sos array must be shape (n_sections, 6), got 0 sections")
    var d = _design_program(DS_SOSFILT_ZI, 2 * nsec)
    d.words[12] = Int64(nsec)
    _design_input(d, sos^)
    d.words[2] = Int64(_out(a, 0, [nsec, 2]))
    _design_run(a, d)


# ---------------------------------------------------------------- spectral density


def _detrend(q: FnIntPtr, fname: String) raises -> Int:
    """`_detrend` over the schema's code: None / False none, 'constant' / 'linear'; True (and any other value,
    which the schema refuses in the same words) a callable's refusal."""
    var code = q[_Q_DETREND]
    if code == 0:
        return SIG_DETREND_NONE
    if code == 11:
        return SIG_DETREND_CONSTANT
    if code == 12:
        return SIG_DETREND_LINEAR
    raise Error("TypeError: mojolearn.signal." + fname + ": detrend must be 'constant', 'linear' or False; a "
                + "callable detrend is not available")


def _average_mean(q: FnIntPtr, fname: String) raises:
    if q[_Q_AVERAGE] == 1:
        raise Error("ValueError: mojolearn.signal." + fname + ": average='median' is not available; use average='mean'")


def _opt(q: FnIntPtr, slot: Int) -> Bool:
    return q[slot] != FN_NONE_INT


struct _Seg(Movable):
    var win: List[Float64]
    var nperseg: Int
    var noverlap: Int
    var nfft: Int

    def __init__(out self):
        self.win = List[Float64]()
        self.nperseg = 0
        self.noverlap = 0
        self.nfft = 0


def _seg_params(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, n: Int, overlap_div: Int, fname: String) raises -> _Seg:
    """`_seg_params`: the window (given values, or the spec's periodic values of nperseg), nperseg, noverlap, nfft."""
    var out = _Seg()
    var w = _window(a, q, f, fname)
    if w.kind == 2:
        out.win = w.values.copy()
        if len(out.win) == 0:
            raise Error("ValueError: window must not be empty")
        if _opt(q, _Q_N) and q[_Q_N] != len(out.win):
            raise Error("ValueError: value specified for nperseg is different from length of window")
        if n < len(out.win):
            raise Error("ValueError: window is longer than input signal")
        out.nperseg = len(out.win)
    else:
        var has_nperseg = _opt(q, _Q_N)
        out.nperseg = sig_seg_nperseg(has_nperseg, q[_Q_N] if has_nperseg else 0, n)
        out.win = window_values(_window_spec_only(w, fname), out.nperseg, False)
    var has_noverlap = _opt(q, _Q_NOVERLAP)
    var has_nfft = _opt(q, _Q_NFFT)
    var seg = sig_seg_finish(out.nperseg, has_noverlap, q[_Q_NOVERLAP] if has_noverlap else 0, has_nfft,
                             q[_Q_NFFT] if has_nfft else 0, overlap_div, fname)
    out.noverlap = seg.noverlap
    out.nfft = seg.nfft
    return out^


def _welch_run(a: FnIntPtr, sig: _Sig, fs: Float64, win: List[Float64], nseg: Int, step: Int, nfft: Int,
               detrend: Int, onesided: Bool, density: Bool) raises:
    """`_welch_job`: f (sized 0, float64 rfftfreq / fftfreq) and Pxx (sized 1, float32, the signal's shape with
    the axis of the kept frequencies)."""
    var nperseg = len(win)
    var keep = nfft // 2 + 1 if onesided else nfft
    var scale = sig_density_scale(win, fs, density)
    _write64(_out(a, 0, [keep]), sig_freq_values(nfft, keep, onesided, fs))
    var y = _out(a, 1, sig.with_axis(keep))
    var job = _filter_job(SIG_OP_WELCH, sig, y, keep, nseg)
    job.words[12] = Int64(nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(nfft)
    job.words[15] = Int64(detrend)
    job.words[17] = Int64(1 if onesided else 0)
    job.words[18] = Int64(Int(bitcast[DType.uint32](Float32(scale))))
    _set_tables(job, _f32(win), List[Float32](), List[Float32]())
    _run(a, job)


def _welch(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_welch`."""
    var fname = String("welch")
    _average_mean(q, fname)
    var fs = f[_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[_Q_ONESIDED] != 0
    var density = q[_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var sp = _seg_params(a, q, f, sig.n, 2, fname)
    var step = sp.nperseg - sp.noverlap
    var nseg = (sig.n - sp.noverlap) // step
    _welch_run(a, sig, fs, sp.win, nseg, step, sp.nfft, detrend, onesided, density)


def _periodogram(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_periodogram`: one Welch segment (window None is the boxcar)."""
    var fname = String("periodogram")
    var fs = f[_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[_Q_ONESIDED] != 0
    var density = q[_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var n = sig.n
    var nperseg = n
    var nfft = n
    if _opt(q, _Q_NFFT):
        var given = q[_Q_NFFT]
        if given < 1:
            raise Error("ValueError: mojolearn.signal.periodogram: nfft must be a positive integer")
        nfft = given
        if given < n:
            nperseg = given
    var w = _window(a, q, f, fname)
    var win: List[Float64]
    if w.kind == 2:
        win = w.values.copy()
        if len(win) != nperseg:
            raise Error("ValueError: the size of the window must be the same size of the input on the specified axis")
    else:
        var spec = WinSpec(WIN_BOXCAR, Float64(0), Float64(0), 0, False)  # window=None is the boxcar
        if w.kind == 1:
            spec = w.spec
        win = window_values(spec, nperseg, False)
    _welch_run(a, sig, fs, win, 1, nperseg, nfft, detrend, onesided, density)


def _segments_run(a: FnIntPtr, op: Int, sig: _Sig, sp: _Seg, nseg: Int, step: Int, onesided: Bool, scale: Float64,
                  mode: Int, edge: Int, padtype: Int, n_tot: Int, detrend: Int, complex: Bool, which: Int) raises:
    """`_segments_out`: the STFT program and its output (sized `which`): the signal's shape with the axis of the kept
    frequencies, the segments last (complex: a trailing (re, im) axis)."""
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    var shape = sig.with_axis(keep)
    shape.append(nseg)
    if complex:
        shape.append(2)
    var y = _out(a, which, shape^)
    var job = _filter_job(op, sig, y, keep, nseg)
    job.words[12] = Int64(sp.nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(sp.nfft)
    job.words[15] = Int64(detrend)
    job.words[17] = Int64(1 if onesided else 0)
    job.words[18] = Int64(Int(bitcast[DType.uint32](Float32(scale))))
    job.words[19] = Int64(mode)
    job.words[20] = Int64(edge)
    job.words[21] = Int64(padtype)
    job.words[22] = Int64(n_tot)
    _set_tables(job, _f32(sp.win), List[Float32](), List[Float32]())
    _run(a, job)


def _stft(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_stft` -> f (sized 0), t (1), Zxx (2: (re, im) pairs)."""
    var fname = String("stft")
    var fs = f[_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[_Q_ONESIDED] != 0
    var padtype = PAD_NONE if q[_Q_BOUNDARY] == -1 else q[_Q_BOUNDARY]
    var padded = q[_Q_PADDED] != 0
    var psd = q[_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var sp = _seg_params(a, q, f, sig.n, 2, fname)
    if detrend != SIG_DETREND_NONE and padtype != PAD_NONE:
        raise Error("ValueError: mojolearn.signal.stft: detrend is available with boundary=None only")
    var step = sp.nperseg - sp.noverlap
    var geo = sig_stft_geometry(sig.n, sp.nperseg, sp.noverlap, padtype, padded)
    var scale = sig_stft_scale(sp.win, fs, psd)
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    _write64(_out(a, 0, [keep]), sig_freq_values(sp.nfft, keep, onesided, fs))
    var half = Float64(sp.nperseg) * Float64(0.5)
    _write64(_out(a, 1, [geo.nseg]),
             sig_segment_times(geo.nseg, half, step, half / fs if padtype != PAD_NONE else Float64(0), fs))
    _segments_run(a, SIG_OP_STFT, sig, sp, geo.nseg, step, onesided, scale, SIG_STFT_COMPLEX, geo.edge, padtype,
                  geo.n_tot, detrend, True, 2)


def _spectrogram(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_spectrogram` -> f (0), t (1), Sxx (2); mode 'psd' (the others refused in the door's words)."""
    var fname = String("spectrogram")
    var mode = q[_Q_SPEC_MODE]
    if mode != 0:
        var name = String("complex")
        if mode == 2:
            name = String("magnitude")
        elif mode == 3:
            name = String("angle")
        elif mode == 4:
            name = String("phase")
        raise Error("ValueError: mojolearn.signal.spectrogram: mode='" + name + "' is not available; use "
                    + "mode='psd' (or stft for the complex values)")
    var fs = f[_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[_Q_ONESIDED] != 0
    var density = q[_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var sp = _seg_params(a, q, f, sig.n, 8, fname)
    var step = sp.nperseg - sp.noverlap
    var nseg = (sig.n - sp.noverlap) // step
    var scale = sig_density_scale(sp.win, fs, density)
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    _write64(_out(a, 0, [keep]), sig_freq_values(sp.nfft, keep, onesided, fs))
    _write64(_out(a, 1, [nseg]), sig_segment_times(nseg, Float64(sp.nperseg) * Float64(0.5), step, Float64(0), fs))
    _segments_run(a, SIG_OP_STFT, sig, sp, nseg, step, onesided, scale, SIG_STFT_PSD, 0, PAD_NONE, sig.n, detrend,
                  False, 2)


def _csd(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_csd` -> f (0), Pxy (1: (re, im) pairs); x and y of one shape."""
    var fname = String("csd")
    _average_mean(q, fname)
    var fs = f[_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[_Q_ONESIDED] != 0
    var density = q[_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var other = _signal(a, q, _A_Y, _Q_Y, fname)
    var same = len(other.dims) == len(sig.dims)
    if same:
        for i in range(len(sig.dims)):  # small-loop(the shape words)
            if other.dims[i] != sig.dims[i]:
                same = False
    if not same:
        raise Error("ValueError: mojolearn.signal.csd: x and y must have the same shape, got "
                    + fn_shape_text(sig.dims) + " and " + fn_shape_text(other.dims))
    var sp = _seg_params(a, q, f, sig.n, 2, fname)
    var step = sp.nperseg - sp.noverlap
    var nseg = (sig.n - sp.noverlap) // step
    var scale = sig_density_scale(sp.win, fs, density)
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    _write64(_out(a, 0, [keep]), sig_freq_values(sp.nfft, keep, onesided, fs))
    var shape = sig.with_axis(keep)
    shape.append(2)
    var y = _out(a, 1, shape^)
    var job = _filter_job(SIG_OP_CSD, sig, y, keep, nseg)
    job.words[12] = Int64(sp.nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(sp.nfft)
    job.words[15] = Int64(detrend)
    job.words[17] = Int64(1 if onesided else 0)
    job.words[18] = Int64(Int(bitcast[DType.uint32](Float32(scale))))
    job.words[22] = Int64(other.address)
    _set_tables(job, _f32(sp.win), List[Float32](), List[Float32]())
    _run(a, job)


def _istft(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_istft` -> t (sized 0, float64), x (1, float32). Zxx is float32 with a trailing (re, im) axis."""
    var fname = String("istft")
    var fs = f[_F_FS]
    if q[_Q_ONESIDED] == 0:
        raise Error("ValueError: mojolearn.signal.istft: input_onesided=False is not available; pass the one-sided "
                    + "STFT of a real signal")
    var boundary = q[_Q_BOUNDARY] != 0
    var psd = q[_Q_SCALING] == 1
    var zx = fn_array(a, q, _A_X, _Q_X, -1)
    if zx.rank() < 1 or zx.dims[zx.rank() - 1] != 2:
        raise Error("TypeError: mojolearn.signal.istft: Zxx is given as (re, im) pairs: a float array whose last axis "
                    + "is 2, got shape " + fn_shape_text(zx.dims))
    var rank = zx.rank() - 1
    if rank < 2:
        raise Error("ValueError: Input stft must be at least 2d!")
    var ta = q[_Q_TIME_AXIS]
    var fa = q[_Q_FREQ_AXIS]
    ta = ta + rank if ta < 0 else ta
    fa = fa + rank if fa < 0 else fa
    if ta == fa:
        raise Error("ValueError: Must specify differing time and frequency axes!")
    if ta != rank - 1 or fa != rank - 2:
        raise Error("ValueError: mojolearn.signal.istft: the frequency and time axes must be the last two "
                    + "(freq_axis=-2, time_axis=-1)")
    var nseg = zx.dims[rank - 1]
    var nfreq = zx.dims[rank - 2]
    var lines = 1
    var lead = List[Int]()
    for i in range(rank - 2):  # small-loop(the leading axes)
        lines *= zx.dims[i]
        lead.append(zx.dims[i])
    var has_nperseg = _opt(q, _Q_N)
    var has_nfft = _opt(q, _Q_NFFT)
    var has_noverlap = _opt(q, _Q_NOVERLAP)
    var lens = sig_istft_lengths(nfreq, has_nperseg, q[_Q_N] if has_nperseg else 0, has_nfft,
                                 q[_Q_NFFT] if has_nfft else 0, has_noverlap, q[_Q_NOVERLAP] if has_noverlap else 0)
    var nperseg = lens.nperseg
    var nfft = lens.nfft
    var step = nperseg - lens.noverlap
    var w = _window(a, q, f, fname)
    var win: List[Float64]
    if w.kind == 2:
        win = w.values.copy()
        if len(win) != nperseg:
            raise Error("ValueError: window must have length of nperseg")
    else:
        win = window_values(_window_spec_only(w, fname), nperseg, False)
    var tables = sig_istft_tables(win, nperseg, nseg, step, boundary, fs, psd)
    var n_out = tables.n_out
    var shape = lead.copy()
    shape.append(n_out)
    var tlen = shape[0]
    _write64(_out(a, 0, [tlen]), sig_sample_times(tlen, fs))
    var y = _out(a, 1, shape^)
    var job = _Job()
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(SIG_OP_ISTFT)
    job.words[1] = Int64(zx.address)
    job.words[2] = Int64(y)
    job.words[7] = Int64(lines)
    job.words[8] = Int64(1)
    job.words[9] = Int64(nfreq)
    job.words[10] = Int64(n_out)
    job.words[11] = Int64(nseg)
    job.words[12] = Int64(nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(nfft)
    job.words[20] = Int64(tables.crop)
    _set_tables(job, _f32(tables.fac), List[Float32](), _f32(tables.norm))
    _run(a, job)


# ---------------------------------------------------------------- wavelets (PyWavelets' names)


def _wavelet_order(a: FnIntPtr, q: FnIntPtr, fname: String) raises -> Int:
    """`_wavelet_order` of the wavelet's TEXT."""
    var name = fn_text(a[_A_WAVELET], q[_Q_WAVELET])
    var order = wavelet_order(name)
    if order == -1:
        raise Error("ValueError: Unknown wavelet name '" + name + "', check wavelist() for the list of available "
                    + "builtin wavelets.")
    if order == 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": the wavelet '" + name + "' is not available (its "
                    + "filter is not derived here); the discrete wavelets are haar, db1 .. db8, sym2 and sym3")
    return order


def _wave_mode(q: FnIntPtr, fname: String) raises -> Int:
    """`_wave_mode` over the schema's code: the SIG_EXT_* modes; 10..14 the names refused in the door's words."""
    var code = q[_Q_EXT]
    if code >= 10:
        var name = String("smooth")
        if code == 11:
            name = String("sp1")
        elif code == 12:
            name = String("antireflect")
        elif code == 13:
            name = String("periodization")
        elif code == 14:
            name = String("per")
        raise Error("ValueError: mojolearn.signal." + fname + ": mode '" + name + "' is not available; the modes are "
                    + "zero, constant, symmetric, reflect, periodic and antisymmetric")
    return code


def _program(mut job: _Job, op: Int, x: Int, y: Int, outer: Int, inner: Int, n: Int, n_out: Int, nc: Int) -> Int:
    """`_program`: append one program's words; returns its first word's index."""
    var at = len(job.words)
    for _ in range(SIG_WORDS):  # small-loop(the program's words)
        job.words.append(Int64(0))
    job.words[at] = Int64(op)
    job.words[at + 1] = Int64(x)
    job.words[at + 2] = Int64(y)
    job.words[at + 3] = Int64(Int(job.tab_b.unsafe_ptr()))
    job.words[at + 4] = Int64(Int(job.tab_a.unsafe_ptr()))
    job.words[at + 7] = Int64(outer)
    job.words[at + 8] = Int64(inner)
    job.words[at + 9] = Int64(n)
    job.words[at + 10] = Int64(n_out)
    job.words[at + 11] = Int64(nc)
    return at


def _wave_job(f: WaveletFilters, dec: Bool) -> _Job:
    """`_wave_job`: the filters (float32) in the job's tables."""
    var job = _Job()
    job.tab_b = _f32(f.dec_lo if dec else f.rec_lo)
    job.tab_a = _f32(f.dec_hi if dec else f.rec_hi)
    return job^


def _dwt(a: FnIntPtr, q: FnIntPtr) raises:
    """`_dwt` -> cA (sized 0), cD (1)."""
    var fname = String("dwt")
    var f = WaveletFilters(_wavelet_order(a, q, fname))
    var mode = _wave_mode(q, fname)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var flen = len(f.dec_lo)
    var job = _wave_job(f, True)
    var n_out = (sig.n + flen - 1) // 2
    var ca = _out(a, 0, sig.with_axis(n_out))
    var cd = _out(a, 1, sig.with_axis(n_out))
    var at = _program(job, SIG_OP_DWT, sig.address, ca, sig.outer, sig.inner, sig.n, n_out, flen)
    job.words[at + 6] = Int64(cd)
    job.words[at + 12] = Int64(mode)
    _run(a, job)


def _wavedec(a: FnIntPtr, q: FnIntPtr) raises:
    """`_wavedec`: one dwt program per level, each reading the previous level's cA. The list [cA_n, cD_n, ...,
    cD_1] is ONE float32 block (sized 0, `coeffs`, the arrays one after another) and each array's length along the
    axis (sized 1, `lengths`, int64). The intermediate cA's are held here; every other array is written in place in
    the block."""
    var fname = String("wavedec")
    var f = WaveletFilters(_wavelet_order(a, q, fname))
    var flen = len(f.dec_lo)
    var mode = _wave_mode(q, fname)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var level = dwt_max_level(sig.n, flen)
    if q[_Q_LEVEL] != FN_NONE_INT:
        level = q[_Q_LEVEL]
        if level < 0:
            raise Error("ValueError: Level value of " + String(level) + " is too low . Minimum level is 0.")
    # the lengths along the axis, level by level (n_k+1 = (n_k + flen - 1) // 2), then the block's layout
    var ns = List[Int]()
    ns.append(sig.n)
    for _ in range(level):  # driver-loop: over the levels (lengths only)
        ns.append((ns[len(ns) - 1] + flen - 1) // 2)
    var per_line = sig.outer * sig.inner
    var total = per_line * ns[level]  # cA_n
    for k in range(level, 0, -1):  # small-loop(the levels: cD_k)
        total += per_line * ns[k]
    var block = _out(a, 0, [total])
    var lengths = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_out(a, 1, [level + 1]))
    lengths[0] = Int64(ns[level])
    for j in range(1, level + 1):  # small-loop(the details, coarsest first)
        lengths[j] = Int64(ns[level + 1 - j])
    if level == 0:
        # the list is [data]: the signal's words, copied once into the block (one memcpy; no program runs)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=block), src=_F32P(unsafe_from_address=sig.address),
                      count=total)
        return
    # the details' offsets in the block: cD_k sits after cA_n and cD_n .. cD_k+1
    var offset_of_detail = List[Int](length=level + 1, fill=0)
    var at_word = per_line * ns[level]
    for k in range(level, 0, -1):  # small-loop(the levels)
        offset_of_detail[k] = at_word
        at_word += per_line * ns[k]
    var job = _wave_job(f, True)
    var x = sig.address
    for k in range(1, level + 1):  # driver-loop: over the levels (one dwt program each)
        var n_out = ns[k]
        var ca: Int
        if k == level:
            ca = block  # cA_n is the block's first array
        else:
            job.held.append(List[Float32](unsafe_uninit_length=max(per_line * n_out, 1)))
            ca = Int(job.held[len(job.held) - 1].unsafe_ptr())
        var cd = block + 4 * offset_of_detail[k]
        var at = _program(job, SIG_OP_DWT, x, ca, sig.outer, sig.inner, ns[k - 1], n_out, flen)
        job.words[at + 6] = Int64(cd)
        job.words[at + 12] = Int64(mode)
        x = ca
    _run(a, job)


def _same_but_axis(x: List[Int], y: List[Int], axis: Int) -> Bool:
    if len(x) != len(y):
        return False
    for i in range(len(x)):  # small-loop(the shape words)
        if i != axis and x[i] != y[i]:
            return False
    return True


def _idwt(a: FnIntPtr, q: FnIntPtr) raises:
    """`_idwt`: either coefficient may be absent (zeros of the other's shape; SHARED NEED X6 lets a C caller omit
    one: GEN marks an array optional only when Python's default is None)."""
    var fname = String("idwt")
    var f = WaveletFilters(_wavelet_order(a, q, fname))
    _ = _wave_mode(q, fname)
    var has_a = a[_A_X] != 0
    var has_d = a[_A_Y] != 0
    if not has_a and not has_d:
        raise Error("ValueError: At least one coefficient parameter must be specified.")
    var job = _wave_job(f, False)
    # a raising call stays out of a conditional expression (AGENTS.md part 6)
    var one_slot = _A_X if has_a else _A_Y
    var one_shape = _Q_X if has_a else _Q_Y
    var one = _signal(a, q, one_slot, one_shape, fname)
    var other_addr: Int
    if not has_a or not has_d:
        job.held.append(List[Float32](length=max(one.outer * one.n * one.inner, 1), fill=Float32(0)))
        other_addr = Int(job.held[len(job.held) - 1].unsafe_ptr())
    else:
        var two = _signal(a, q, _A_Y, _Q_Y, fname)
        if len(two.dims) != len(one.dims) or not _same_but_axis(one.dims, two.dims, -1) or two.n != one.n:
            raise Error("ValueError: Mismatch in shape of approximation and detail coefficients.")
        other_addr = two.address
    var a_addr = one.address if has_a else other_addr
    var d_addr = other_addr if has_a else one.address
    var flen = len(f.rec_lo)
    var full = 2 * one.n - flen + 2
    if full < 1:
        raise Error("ValueError: mojolearn.signal.idwt: the coefficients are shorter than the filter")
    var y = _out(a, 0, one.with_axis(full))
    var at = _program(job, SIG_OP_IDWT, a_addr, y, one.outer, one.inner, one.n, full, flen)
    job.words[at + 5] = Int64(d_addr)
    job.words[at + 13] = Int64(one.n)
    _run(a, job)


def _waverec(a: FnIntPtr, q: FnIntPtr) raises:
    """`_waverec` over the C form of the coefficient list: `coeffs` ONE float32 block (the arrays' C-order elements
    one after another, [cA_n, cD_n, ..., cD_1]), `coeff_lengths` each array's length along the axis, `coeff_shape`
    the first array's shape. idwt from the coarsest level up (one program each); a cA one longer than its cD is
    read without its last word, as pywt crops it. One coefficient: the result is that array."""
    var fname = String("waverec")
    var block = fn_array(a, q, _A_X, _Q_X, -1)
    var lens = fn_numbers(a[_A_LA], q[_Q_NA])
    var shape0_words = fn_numbers(a[_A_LB], q[_Q_NB])
    if len(lens) < 1:
        raise Error("ValueError: Coefficient list too short (minimum 1 arrays required).")
    var f = WaveletFilters(_wavelet_order(a, q, fname))
    _ = _wave_mode(q, fname)
    var flen = len(f.rec_lo)
    if len(shape0_words) < 1:
        raise Error("ValueError: mojolearn.signal.waverec: coeff_shape (the first coefficient's shape) is required")
    var dims0 = List[Int]()
    for i in range(len(shape0_words)):  # small-loop(the shape words)
        dims0.append(Int(shape0_words[i]))
    var axis = _axis(q[_Q_AXIS], len(dims0))
    if dims0[axis] != Int(lens[0]):
        raise Error("ValueError: mojolearn.signal.waverec: coeff_lengths[0] is " + String(Int(lens[0]))
                    + ", coeff_shape gives " + String(dims0[axis]) + " along the axis")
    var outer = 1
    for i in range(axis):  # small-loop(the axes before)
        outer *= dims0[i]
    var inner = 1
    for i in range(axis + 1, len(dims0)):  # small-loop(the axes after)
        inner *= dims0[i]
    var per_line = outer * inner
    var total = 0
    for i in range(len(lens)):  # small-loop(the coefficient arrays)
        total += per_line * Int(lens[i])
    if total != block.count():
        raise Error("ValueError: coefficient shape mismatch")
    if len(lens) == 1:
        # one coefficient: the result is that array, copied once (one memcpy)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=_out(a, 0, dims0^)),
                      src=_F32P(unsafe_from_address=block.address), count=total)
        return
    var job = _wave_job(f, False)
    var a_addr = block.address
    var a_len = Int(lens[0])
    var at_word = per_line * a_len
    var count = len(lens)
    for i in range(1, count):  # driver-loop: over the levels, coarsest first
        var d_len = Int(lens[i])
        if a_len != d_len and a_len != d_len + 1:
            raise Error("ValueError: coefficient shape mismatch")
        var d_addr = block.address + 4 * at_word
        at_word += per_line * d_len
        var full = 2 * d_len - flen + 2
        var y: Int
        if i == count - 1:
            var shape = dims0.copy()
            shape[axis] = full
            y = _out(a, 0, shape^)
        else:
            job.held.append(List[Float32](unsafe_uninit_length=max(per_line * full, 1)))
            y = Int(job.held[len(job.held) - 1].unsafe_ptr())
        var at = _program(job, SIG_OP_IDWT, a_addr, y, outer, inner, d_len, full, flen)
        job.words[at + 5] = Int64(d_addr)
        job.words[at + 13] = Int64(a_len)
        a_addr = y
        a_len = full
    _run(a, job)


def _cwt(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_cwt` -> coefs (sized 0, float32 (len(scales),) + data.shape), frequencies (1, float64). method 'conv' (the
    schema refuses the others in the door's words)."""
    var fname = String("cwt")
    var name = fn_text(a[_A_WAVELET], q[_Q_WAVELET])
    var kind = cwt_kind(name)
    if kind == 0:
        raise Error("ValueError: mojolearn.signal.cwt: the wavelet '" + name + "' is not available; the continuous "
                    + "wavelets are morl and mexh")
    var period = f[_F_PERIOD]
    var precision = q[_Q_PRECISION]
    if precision < 1 or precision > CWT_MAX_PRECISION:
        raise Error("ValueError: mojolearn.signal.cwt: precision must be between 1 and " + String(CWT_MAX_PRECISION)
                    + " (the wavelet on 2**precision points), got " + String(precision))
    var scales = fn_numbers(a[_A_LA], q[_Q_NA])
    if len(scales) == 0:
        raise Error("ValueError: mojolearn.signal.cwt: scales must not be empty")
    for i in range(len(scales)):  # small-loop(the scales)
        if not (scales[i] > Float64(0)):
            raise Error("ValueError: `scales` must only include positive values")
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var tables = CwtTables(kind, precision)
    var shape = List[Int]()
    shape.append(len(scales))
    for i in range(len(sig.dims)):  # small-loop(the shape words)
        shape.append(sig.dims[i])
    var plan = sig_cwt_plan(tables, scales, period)
    var out = _out(a, 0, shape^)
    _write64(_out(a, 1, [len(scales)]), plan.freqs)
    var per = sig.outer * sig.n * sig.inner
    var job = _Job()
    for si in range(len(scales)):  # driver-loop: over the scales (the float32 tables)
        job.tabs.append(_f32(plan.taps[si]))
    for si in range(len(scales)):  # driver-loop: over the scales (the program words)
        var m = len(job.tabs[si])
        var at = len(job.words)
        for _ in range(SIG_WORDS):  # small-loop(the program's words)
            job.words.append(Int64(0))
        job.words[at] = Int64(SIG_OP_CWT)
        job.words[at + 1] = Int64(sig.address)
        job.words[at + 2] = Int64(out + 4 * per * si)
        job.words[at + 3] = Int64(Int(job.tabs[si].unsafe_ptr()))
        job.words[at + 7] = Int64(sig.outer)
        job.words[at + 8] = Int64(sig.inner)
        job.words[at + 9] = Int64(sig.n)
        job.words[at + 10] = Int64(sig.n)
        job.words[at + 11] = Int64(m)
        job.words[at + 12] = Int64((m - 2) // 2)
        job.words[at + 18] = Int64(Int(bitcast[DType.uint32](plan.gain[si])))
    _run(a, job)


# ---------------------------------------------------------------- change points


def _cusum(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_cusum` -> s_pos (sized 0), s_neg (1)."""
    var fname = String("cusum")
    var target = Float32(f[_F_TARGET])
    var k = Float32(f[_F_K])
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var pos = _out(a, 0, sig.dims.copy())
    var neg = _out(a, 1, sig.dims.copy())
    var job = _filter_job(SIG_OP_CUSUM, sig, pos, sig.n, 1)
    job.words[6] = Int64(neg)
    job.words[18] = Int64(Int(bitcast[DType.uint32](target)))
    job.words[19] = Int64(Int(bitcast[DType.uint32](k)))
    _run(a, job)


def _bocpd(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_bocpd` -> R (sized 0, float64 (n + 1, n + 1)), maxes (1, int64 (n + 1,)). The data are float64 (the
    call's cast), (n,) or (n, 1)."""
    var fname = String("online_changepoint_detection")
    var lam = f[_F_LAM]
    var alpha = f[_F_ALPHA]
    var beta = f[_F_BETA]
    var kappa = f[_F_KAPPA]
    var mu = f[_F_MU]
    if not (lam >= Float64(1)) or not (alpha > Float64(0)) or not (beta > Float64(0)) or not (kappa > Float64(0)):
        raise Error("ValueError: mojolearn.signal.online_changepoint_detection: lam must be at least 1 and alpha, "
                    + "beta, kappa positive")
    var x = fn_array(a, q, _A_X, _Q_X, -1)
    var n = 0
    var d = 0
    if x.rank() == 1:
        n = x.dims[0]
        d = 1
    elif x.rank() == 2:
        n = x.dims[0]
        d = x.dims[1]
    else:
        raise Error("ValueError: mojolearn.signal." + fname + ": the signal must be 1-D or 2-D (n_samples, "
                    + "n_features), got shape " + fn_shape_text(x.dims))
    if d != 1:
        raise Error("ValueError: mojolearn.signal.online_changepoint_detection: data must be one-dimensional")
    if (n + 1) * (n + 1) > (1 << 28):
        raise Error("ValueError: mojolearn.signal.online_changepoint_detection: the (n + 1) x (n + 1) run-length "
                    + "matrix of " + String(n) + " samples needs more than 2**28 words")
    var r = _out(a, 0, [n + 1, n + 1])
    var maxes = _out(a, 1, [n + 1])
    var job = _Job()
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(SIG_OP_BOCPD)
    job.words[1] = Int64(x.address)
    job.words[2] = Int64(r)
    job.words[6] = Int64(maxes)
    job.words[7] = Int64(1)
    job.words[8] = Int64(1)
    job.words[9] = Int64(n)
    job.words[10] = Int64(n)
    job.words[11] = Int64(1)
    job.words[19] = Int64(Int(bitcast[DType.uint64](lam)))
    job.words[20] = Int64(Int(bitcast[DType.uint64](alpha)))
    job.words[21] = Int64(Int(bitcast[DType.uint64](beta)))
    job.words[22] = Int64(Int(bitcast[DType.uint64](kappa)))
    job.words[23] = Int64(Int(bitcast[DType.uint64](mu)))
    _run(a, job)


def signal_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The signal functions' typed entry (module note)."""
    try:
        if (na != SIGNAL_FN_ADDRESSES or np != SIGNAL_FN_INTS or nf != SIGNAL_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: signal function entry: the request layout differs")
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        if operation == _OP_LFILTER:
            _lfilter(a, q)
        elif operation == _OP_SOSFILT:
            _sosfilt(a, q)
        elif operation == _OP_FILTFILT:
            _filtfilt(a, q)
        elif operation == _OP_SOSFILTFILT:
            _sosfiltfilt(a, q)
        elif operation == _OP_UPFIRDN:
            _upfirdn(a, q, f)
        elif operation == _OP_RESAMPLE_POLY:
            _resample_poly(a, q, f)
        elif operation == _OP_GET_WINDOW:
            _get_window(a, q, f)
        elif operation == _OP_FIRWIN:
            _firwin(a, q, f)
        elif operation == _OP_BUTTER:
            _iirfilter(a, q, f, FT_BUTTER)
        elif operation == _OP_CHEBY1:
            _iirfilter(a, q, f, FT_CHEBY1)
        elif operation == _OP_CHEBY2:
            _iirfilter(a, q, f, FT_CHEBY2)
        elif operation == _OP_LFILTER_ZI:
            _lfilter_zi(a, q)
        elif operation == _OP_SOSFILT_ZI:
            _sosfilt_zi(a, q)
        elif operation == _OP_WELCH:
            _welch(a, q, f)
        elif operation == _OP_PERIODOGRAM:
            _periodogram(a, q, f)
        elif operation == _OP_STFT:
            _stft(a, q, f)
        elif operation == _OP_ISTFT:
            _istft(a, q, f)
        elif operation == _OP_SPECTROGRAM:
            _spectrogram(a, q, f)
        elif operation == _OP_CSD:
            _csd(a, q, f)
        elif operation == _OP_DWT:
            _dwt(a, q)
        elif operation == _OP_IDWT:
            _idwt(a, q)
        elif operation == _OP_WAVEDEC:
            _wavedec(a, q)
        elif operation == _OP_WAVEREC:
            _waverec(a, q)
        elif operation == _OP_CWT:
            _cwt(a, q, f)
        elif operation == _OP_CUSUM:
            _cusum(a, q, f)
        elif operation == _OP_BOCPD:
            _bocpd(a, q, f)
        else:
            raise Error("RuntimeError: unknown signal function " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
