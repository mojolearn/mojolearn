# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SIGNAL FUNCTIONS' TYPED ENTRY (lane P3-F4 FN-SIGNAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN
the door sequences"): the work bindings/signal_door.mojo `x_signal_prepare` / `x_signal_finish` do around RUN, moved
into core, Python-free, for the 26 public functions of `mojolearn.signal` (WaveletPacket and Pelt are member families
of lane N-SIGSPEC): the refusals in the door's words and order, the coefficient tables (signal/design.mojo, the host
column's units, as the door makes them), the program words (signal/sig_plan.mojo), RUN on the column's signal table
"mojolearn.signal.v1" (operation 0 over the words: signal/host/native_entry.mojo, signal/native_entry.mojo), and the
results the door's PACK makes (frequencies, times, the designs' forms). The plan rules the door already calls are
core's (signal/sig_decide.mojo, signal/design.mojo, signal/windows.mojo, signal/wavelets.mojo): called here, never
copied. The generic C function call reaches this entry through core/function_rows_f4.mojo; the Python door keeps its
own sequence until the Python pass, which switches `x_signal_prepare`'s functions to this entry and deletes them.

  0 lfilter  1 sosfilt  2 filtfilt  3 sosfiltfilt  4 upfirdn  5 resample_poly  6 get_window  7 firwin  8 butter
  9 cheby1  10 cheby2  11 lfilter_zi  12 sosfilt_zi  13 welch  14 periodogram  15 stft  16 istft  17 spectrogram
  18 csd  19 dwt  20 idwt  21 wavedec  22 waverec  23 cwt  24 cusum  25 online_changepoint_detection
  (lane w530-t15) 26 detrend  27 convolve  28 correlate  29 zpk2tf  30 zpk2sos  31 sos2tf, and scipy.integrate's
  32 trapezoid  33 cumulative_trapezoid  34 simpson  (lane w751) 35 romb  36 cumulative_simpson
  (core/schema/functions/integrate.json: module `integrate`, this table). Their request words: detrend data 0 (ints 0 ..,
  cast float32), axis 36, type 46 (11 constant, 12 linear), bp the list A (address 6, count 65); convolve / correlate in1 0 (ints 0 .., dtype 67), in2 1 (ints 9 .., dtype 69),
  taken as given and cast here once, mode 52 (0 full, 1 same, 2 valid), method 39 (0 auto, 1 direct, 2 fft); zpk2tf /
  zpk2sos z 0 (dtype 67), p 1 (dtype 69), taken as given (complex128 or real), k the list A, zpk2sos pairing 39 (-1
  None, ZP_*), analog 57; sos2tf sos 4 (float64); the integrals y 0 (float64), x 1 (float64, optional), dx float 0,
  axis 36, cumulative_trapezoid's initial float 4 (its absent-value flag int 77).

C FORMS OF PYTHON VALUES (audit P3-F4: the settled forms; core/schema/functions/signal.json says the same):
  - a window: ONE value whose KIND decides, as Python's `type(window)` decides in the door (bindings/signal_door.mojo
    `_window_spec` :752-798, `_is_array_like` :989-999): TEXT a name ("hann"); a TEXT LIST (MOJOLEARN_VALUE_TEXTS,
    the core's items joined by "\x1f") Python's (name, *params) tuple, each parameter as its text ("kaiser", "8.6";
    "dpss", "3"; "exponential", "None", "3.0"); a NUMBER (int / float / bool) Kaiser's beta; a NUMBER LIST or an
    ARRAY the window's values (Python's list / ndarray); None. The schema's union forms write the form word (int 78:
    0 None, 1 text, 2 number, 3 values); the length of a list never decides (an empty list is values, refused in
    Python's words; never None);
  - complex arrays are complex dtypes (the ONE dtype table, audit-p3-f3a D1): stft's Zxx and csd's Pxy are complex64
    fields (MOJOLEARN_DTYPE_C64, interleaved float32, extents the logical shape), as Python returns them; istft takes
    complex64 (complex128 cast once by the core), a real array refused in the door's words; butter / cheby1 / cheby2's
    zpk roots are complex128 fields (Python returns lists of Python complex numbers: float64 parts);
  - wavedec's list [cA_n, cD_n, ..., cD_1] is the RESULT's fields "coeffs_0" .. "coeffs_<level>" in that order
    (each of its own shape); waverec takes the list as the ARRAY LIST "coeffs" (audit-p3-f3a L1 / audit-p3-f8
    R2-F8e': the key given once per array, in order, any rank), so wavedec's fields given back round-trip;
  - a design's output forms are separate fields: b, a (output='ba'), z, p, k ('zpk'), sos ('sos');
  - every absent value (None) is the param's absent-value flag (`none_flag_word`, audit-p3-f3b SN5), never an in-band
    number a caller could give.

THE REQUEST (descriptor; borrowed until return):
  addresses (SIGNAL_FN_ADDRESSES): 0 the signal (x, data, Zxx; float32 / complex64, the call's cast) or waverec's
    ARRAY LIST table, 1 the second array (csd's y, idwt's cD, lfilter / sosfilt's zi; float32), 2 the column's signal
    table (the route row's companion), 3 the entry's own FnResult (written into the entry's own copy of the address
    words; the call lends 0 here), 4 b / sos / h / coefficients (float64), 5 a (float64), 6 list A (float64 words:
    Wn, cutoff, scales), 7 the window's TEXT, 8 the window's values (float64 words), 9 the wavelet's TEXT, 10 (lane
    w890; the entry's own copy only) the call's core/device_lent.mojo LentAnswers when an array was lent on the device,
    else 0, 11 (the entry's own copy only) the SIG_ON_* bits of the program's arrays (signal/sig_plan.mojo ARRAYS ON THE
    DEVICE)
  ints (SIGNAL_FN_INTS): 0..8 / 9..17 / 18..26 / 27..35 the rank (rank_pack) and extents (extents_pack) of addresses
    0, 1, 4, 5; 36 axis; 37 padtype (PAD_*; -1 None: a spelling union's none form); 38 padlen; 39 method (filtfilt
    0 pad, 1 gust; cwt 0 conv); 40 up (welch, periodogram, spectrogram, csd: the spectra are kept, `_kept_spectra`); 41 down; 42 the extension mode (upfirdn / resample_poly 0 constant; the
    wavelets' SIG_EXT_* codes); 43 Nx / numtaps / N / nperseg; 44 noverlap; 45 nfft; 46
    detrend (0 None / False, 1 True, 11 constant, 12 linear); 47 return_onesided / input_onesided; 48 scaling (1
    density / psd, 0 spectrum); 49 average (0 mean, 1 median); 50 boundary (stft: -1 None else PAD_*; istft: its
    truth); 51 padded; 52 spectrogram mode (0 psd: its row refuses the others; not read); 53 pass_zero (its
    int / truth when int 79 is 0, the spelling's code 0 lowpass, 1 bandstop, 2 bandpass, 3 highpass when it is 1);
    54 scale; 55 fftbins; 56 btype (BT_*); 57 analog; 58 output (IIR_ZPK, IIR_BA, IIR_SOS); 59 level (filtfilt:
    irlen, lane w671); 60
    time_axis; 61 freq_axis; 62 precision; 63 the window text's bytes; 64 the wavelet text's bytes; 65 list A's
    count; 66 the window values' count; 67 the dtype of address 0 (istft's Zxx: 68), 69 of address 1 (dtype_pack; its
    DEVICE_ARRAY_BIT says the array was lent on the device: the schema's "device_read", lane w890); of the operations
    that take b / sos / h (0 .. 4, 11, 12, 31) 43 and 44 are the dtypes of addresses 4 and 5 (lane w1281);
    the absent-value flags (nonzero: given): 70 padlen, 71 Nx / numtaps / N / nperseg, 72 noverlap, 73 nfft,
    74 level / irlen, 75 fs, 76 width, 77 cval; 78 the window's form word, 79 pass_zero's form word
  floats (SIGNAL_FN_FLOATS): 0 fs, 1 width, 2 rp, 3 rs, 4 cval, 5 the window as a number (written by the union's
    number form into word SIGNAL_FN_INTS + 5), 6 target, 7 k, 8 sampling_period, 9 lam, 10 alpha, 11 beta, 12
    kappa, 13 mu
THE RESULT WORD: the RESULT handle this entry mints (`entry_result`, audit-p3-f3b SN2: core/fn_entry_kit.mojo
`FnResult`), its fields named as the schema's outputs (each allocated once its shape is known, absent when Python
does not return it: lfilter's zf without zi, the design forms not asked for).

CARE: per call, as the door: the casts the call makes, the coefficient tables (a few words), the program words, ONE
RUN of the column's table (a driver loop over levels / scales inside it, as the door's), the outputs allocated once,
the frequency / time vectors (made in the same RUN: signal/window_units.mojo, THE AXES). State: none. A call lent an
array on the device (lane w890) runs the same programs on the session's queue: the array is read where it lies and every
field is made there; a call given host arrays pays two bit tests, and one test an output.
"""
from std.memory import bitcast, unsafe_memcpy
from max.gpu.host import DeviceBuffer
from core.device_lent import (  # lane w890
    LentAnswers, device_answer_end, device_view, device_words_copy, on_device_array, words_home,
)
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.lent_wide import LentWide  # scipy.integrate's sample integrals of a float32 tensor
from core.host_parallel import host_parallelize
from core.session_context import sequence_ctx
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import (
    FnArray, FnF32, fn_array, fn_as_f32, fn_numbers, fn_table_call, fn_shape_text, fn_text,
    FnResult, fn_result_alloc, fn_own_addresses, FnIntPtr, FnF64Ptr, FN_F32, FN_F64, FN_I64, FN_C64, FN_C128,
    FN_I32, fn_is_integer,
)
from core.fn_words import fn_given, fn_word_int
from core.member_dtypes import MEMBER_BOOL
from core.d64_words import dv
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from signal.table_windows import table_window
from signal.window_name import window_named
from signal.native_abi import SIGNAL_OP_RUN_WORDS
from signal.dft64 import wavelet_central
from signal.wavelets import WaveletFilters, wavelet_order, dwt_max_level, CwtTables, cwt_kind, CWT_MAX_PRECISION
from core.signal_lengths import (
    SIG_EXT_ZERO, SIG_EXT_CONSTANT, SIG_EXT_SYMMETRIC, SIG_EXT_REFLECT, SIG_EXT_PERIODIC, SIG_EXT_ANTISYMMETRIC,
    PAD_NONE, PAD_ODD, PAD_EVEN, PAD_CONSTANT, PAD_ZEROS, SIG_EXT_PERIODIZATION, dwt_length, idwt_length,
    sig_output_len, sig_pad_edge, sig_resample_identity, sig_seg_nperseg, sig_seg_finish, sig_stft_geometry,
    sig_istft_lengths, sig_gcd,
)
from signal.sig_body import SIG_DETREND_NONE, SIG_DETREND_CONSTANT, SIG_DETREND_LINEAR
from signal.sig_plan import (
    SIG_WORDS, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT, SIG_OP_UPFIRDN, SIG_OP_WELCH,
    SIG_OP_STFT, SIG_OP_CSD, SIG_OP_ISTFT, SIG_OP_DWT, SIG_OP_IDWT, SIG_OP_CWT, SIG_OP_CUSUM, SIG_OP_BOCPD,
    SIG_STFT_COMPLEX, SIG_STFT_PSD, SIG_OP_DESIGN, DS_WINDOW, DS_FIRWIN, DS_IIR, DS_LFILTER_ZI, DS_SOSFILT_ZI,
    SIG_OP_DETREND, SIG_OP_CONV, SIG_OP_FFTCONV, SIG_OP_INTEGRATE, DS_ZPK2TF, DS_ZPK2SOS, DS_SOS2TF, welch_centre,
    welch_sxx, SIG_AVG_MEAN, SIG_AVG_MEDIAN, SIG_ON_ANSWER, SIG_ON_SECOND, SIG_ON_STATE, SIG_ON_X,
    SIG_ON_TABLES,
)
from signal.sig_body import TREND_CHUNK, CONV_OUT_F32, CONV_OUT_I64, CONV_OUT_I32, CONV_OUT_BOOL
from signal.ntt_body import ntt_length_log, ntt_pays  # lane w705b: the exact integer convolution by transform
from core.admitted_cast_elements import admitted_cast_elements
from core.hotpath_impl import HP_I32, HP_I64, HP_U8
from signal.integ_body import INTEG_TRAPEZOID, INTEG_SIMPSON, INTEG_CUMULATIVE_SIMPSON, INTEG_ROMB
from signal.gust import gust_m
from signal.design_words import ZP_NEAREST, ZP_KEEP_ODD, ZP_MINIMAL, zpk2sos_slots
from checks.numerics import identical_mul64, identical_log64
from signal.windows import (
    WinSpec, WIN_KAISER, WIN_BOXCAR, WIN_GIVEN, WIN_HAMMING,
)
from signal.design import (
    window_check, firwin_edges, kaiser_atten, kaiser_beta, iir_check, normalize_ba,
    lfilter_zi_design, lfilter_zi_states, sosfilt_zi_design, design_error, FT_BUTTER, FT_CHEBY1, FT_CHEBY2,
    BT_LOWPASS, iir_design, zpk2sos,
)
from signal.window_units import (
    AskWords, WS_DENSITY, WS_ISTFT_PSD, WS_ISTFT_SPECTRUM, WS_SPECTRUM, WS_STFT_PSD, WS_STFT_SPECTRUM, WindowAsk,
    frequency_axis, segment_axis,
)
from signal.more_cells import MC_COHERENCE
from signal.device.coef_device import (  # lane w1281
    CoefArray, CoefTables, coef_answered, coef_ba_lead, coef_ba_tables, coef_sos2tf, coef_sos_steady, coef_sos_tables,
    coef_sos_words, coef_steady, coef_take, coef_taps, coef_zpk2sos, coef_zpk2tf, coef_zpk_words,
)
from signal.device.sig_device import sig_climbs_device  # lane w910
from signal.samples_run import SampleTables, samples_run, samples_words, wide_words
from signal.design_words import IIR_ZPK, IIR_BA, IIR_SOS, iir_out_words
from signal.sig_decide import sig_sos_ntaps, sig_resample_plan, sig_istft_n_out, sig_firwin_cut, sig_cwt_plan

comptime SIGNAL_FN_ABI = "mojolearn.signal.functions.v1"
#: ONE ENTRY, TWO MODULES (lane w530-t15): operations 32-34 are SciPy's scipy.integrate.trapezoid,
#: cumulative_trapezoid and simpson, public in the module `integrate` (core/schema/functions/integrate.json, its own
#: "module", SciPy's namespace) yet served by this table. Reason: their RUN is the signal family's (the program
#: INTEGRATE of signal/sig_plan.mojo over signal/integ_body.mojo, the line geometry, the host column's task split and
#: the device launches of this binding), so a second family table and binding would duplicate that plumbing for three
#: operations (AGENTS.md "No duplicates"). The table's name says where the code lives, never the public module.
comptime SIGNAL_FN_OPERATION_COUNT = 39
comptime SIGNAL_FN_OPERATIONS = "0 lfilter -;1 sosfilt -;2 filtfilt -;3 sosfiltfilt -;4 upfirdn -;5 resample_poly -;6 get_window -;7 firwin -;8 butter -;9 cheby1 -;10 cheby2 -;11 lfilter_zi -;12 sosfilt_zi -;13 welch -;14 periodogram -;15 stft -;16 istft -;17 spectrogram -;18 csd -;19 dwt -;20 idwt -;21 wavedec -;22 waverec -;23 cwt -;24 cusum -;25 online_changepoint_detection -;26 detrend -;27 convolve -;28 correlate -;29 zpk2tf -;30 zpk2sos -;31 sos2tf -;32 trapezoid -;33 cumulative_trapezoid -;34 simpson -;35 romb -;36 cumulative_simpson -;37 decimate -;38 coherence -"
comptime SIGNAL_FN_ADDRESSES = 12
comptime SIGNAL_FN_INTS = 80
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
comptime _A_LENT = 10
comptime _A_PLACES = 11
comptime _Q_X = 0
comptime _Q_Y = 9
comptime _Q_B = 18
comptime _Q_A = 27
comptime _Q_AXIS = 36
comptime _Q_PADTYPE = 37
comptime _Q_PADLEN = 38
comptime _Q_METHOD = 39
comptime _Q_UP = 40
comptime _Q_KEEP = 40  # welch, periodogram, spectrogram, csd (no rate there): not 0, the spectra are a field too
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
comptime _Q_ZXX_DTYPE = 68
comptime _Q_PADLEN_GIVEN = 70
comptime _Q_N_GIVEN = 71
comptime _Q_NOVERLAP_GIVEN = 72
comptime _Q_NFFT_GIVEN = 73
comptime _Q_LEVEL_GIVEN = 74
comptime _Q_FS_GIVEN = 75
comptime _Q_WIDTH_GIVEN = 76
comptime _Q_CVAL_GIVEN = 77
comptime _Q_WIN_FORM = 78
comptime _Q_PZ_FORM = 79
#: lane w530-t15: the dtypes of convolve / correlate's in1, in2 and zpk2tf / zpk2sos's z, p (dtype_pack; arrays taken
#: as given), the convolution's mode (spectrogram's mode word), method and zpk2sos's pairing (word 39)
comptime _Q_DT1 = 67
comptime _Q_DT2 = 69
#: lane w1281: the dtype words of addresses 4 and 5 (b / sos / h, a), of the operations that read no count and no overlap
comptime _Q_DTB = 43
comptime _Q_DTA = 44
#: the schema's "device_answers" of the designs of numbers (get_window, firwin, butter, cheby1, cheby2: they take no array and
#: read no overlap): 1 where the caller keeps the answer on the device
comptime _Q_STAYS = 44
comptime _Q_CONV_MODE = 52
comptime _Q_PAIRING = 39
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
comptime _OP_DETREND = 26
comptime _OP_CONVOLVE = 27
comptime _OP_CORRELATE = 28
comptime _OP_ZPK2TF = 29
comptime _OP_ZPK2SOS = 30
comptime _OP_SOS2TF = 31
comptime _OP_TRAPEZOID = 32
comptime _OP_CUMTRAPZ = 33
comptime _OP_SIMPSON = 34
comptime _OP_ROMB = 35  # lane w751
comptime _OP_CUMSIMPSON = 36
comptime _OP_DECIMATE = 37  # (37 and 38: 35 and 36 are the quadrature pair, in one range with the trapezoid's)
comptime _OP_COHERENCE = 38

#: firwin's pass_zero names: the spelling form's codes in int 53, read only when its form word (int 79) is 1. Audit
#: P3-F4: the lane packed the names as -1000001 .. -1000004 in the int slot itself, so a caller giving
#: pass_zero=-1000001 (Python: a true int) got 'lowpass''s cutoff refusal.
comptime _PZ_LOWPASS = 0
comptime _PZ_BANDSTOP = 1
comptime _PZ_BANDPASS = 2
comptime _PZ_HIGHPASS = 3
#: the window's form word (int 78)
comptime _WIN_NONE = 0
comptime _WIN_TEXT = 1
comptime _WIN_NUMBER = 2
comptime _WIN_VALUES = 3
#: the words per item of the ARRAY LIST table (audit-p3-f3a L1, unnamed, any_rank): address, cols, dtype, the
#: address of the item's 9-word shape block [rank, extent 0 .. 7]
comptime _LIST_WORDS = 4

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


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
    var axis = _axis(q[unsafe_offset=_Q_AXIS], x.rank())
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
    var vals = List[Float32](capacity=max(len(values), 1))
    for i in range(len(values)):  # small-loop(a coefficient table's words)
        vals.append(Float32(values[i]))
    if len(vals) == 0:
        vals.append(Float32(0))
    return vals^


def _out(a: FnIntPtr, which: Int, var shape: List[Int]) raises -> Int:
    """Field `which` of the call's RESULT (the entry's FnResult at address slot 3), `shape`: its first element, on the
    device when the call was lent an array there (lane w890)."""
    if a[unsafe_offset=_A_LENT] != 0:
        return _lent_fields(a)[].alloc(_fields_at(a)[], which, shape)
    return fn_result_alloc(a[unsafe_offset=_A_ALLOC], which, shape)


def _out_here(a: FnIntPtr, which: Int, var shape: List[Int]) raises -> Int:
    """`_out` of a field whose few words the host has (cwt's frequencies), in host memory whatever the call was lent."""
    return fn_result_alloc(a[unsafe_offset=_A_ALLOC], which, shape)


def _fields_at(a: FnIntPtr) -> MutPointer[FnResult, MutUntrackedOrigin]:
    return MutPointer[FnResult, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_ALLOC])


def _lent_fields(a: FnIntPtr) -> MutPointer[LentAnswers, MutUntrackedOrigin]:
    return MutPointer[LentAnswers, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_LENT])


def _places(operation: Int, a: FnIntPtr, q: FnIntPtr) -> Int:
    """The SIG_ON_* bits of the call's arrays (0: every one is in host memory). Two bit tests a call, three
    of an operation that takes coefficients; waverec's are its list's items', a test an item (`_waverec` marks each
    program's own). A design of numbers has one word, whether its answer stays there."""
    var places = 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if operation >= _OP_GET_WINDOW and operation <= _OP_CHEBY2:
            return SIG_ON_ANSWER if fn_word_int(q, _Q_STAYS) != 0 else 0
        if on_device(q[unsafe_offset=_Q_DT1] | q[unsafe_offset=_Q_ZXX_DTYPE]):
            places = SIG_ON_X | SIG_ON_ANSWER
        if (operation <= _OP_UPFIRDN or operation == _OP_LFILTER_ZI or operation == _OP_SOSFILT_ZI
                or operation == _OP_SOS2TF) and on_device(q[unsafe_offset=_Q_DTB] | q[unsafe_offset=_Q_DTA]):
            places |= SIG_ON_TABLES | SIG_ON_ANSWER
        if on_device(q[unsafe_offset=_Q_DT2]):
            var second = (operation == _OP_CSD or operation == _OP_COHERENCE or operation == _OP_CONVOLVE
                          or operation == _OP_CORRELATE
                          or (operation >= _OP_TRAPEZOID and operation <= _OP_CUMSIMPSON))  # (scipy.integrate's x: lane w910)
            places |= SIG_ON_ANSWER | (SIG_ON_SECOND if second else SIG_ON_STATE)
        if operation == _OP_WAVEREC and a[unsafe_offset=_A_X] != 0:
            var t = _I64P(unsafe_from_address=a[unsafe_offset=_A_X])
            for i in range(Int(t[unsafe_offset=0])):  # small-loop(the list's arrays: one a level)
                if on_device(Int(t[unsafe_offset=1 + _LIST_WORDS * i + 2])):
                    places = SIG_ON_ANSWER
    return places


def _first_word(a: FnIntPtr, y: Int) raises -> Float32:
    """The first word of a float32 answer: one word read back (with its wait) from an answer on the device."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if a[unsafe_offset=_A_LENT] != 0:
            var word = List[Float32](length=1, fill=Float32(0))
            var ctx = sequence_ctx()
            var view = device_view[DType.float32](ctx, y, 1)
            ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=Int(word.unsafe_ptr())), src_buf=view)
            ctx.synchronize()
            _ = view^  # read by the copy above
            return word[0]
    return _F32P(unsafe_from_address=y)[unsafe_offset=0]


def _out_named(a: FnIntPtr, var name: String, dtype: Int, var shape: List[Int]) raises -> Int:
    """A field whose name only this call knows (wavedec's "coeffs_<i>": Python's list, one field per item, in list
    order), declared in the FnResult then allocated."""
    var r = _fields_at(a)
    var which = r[].named(name^, dtype)  # core/fn_entry_kit.mojo FnResult.named: a list's per-item field
    return _out(a, which, shape^)


def _out64(a: FnIntPtr, which: Int, n: Int) raises -> AskWords:
    """Field `which`, a float64 vector of n words, for `_write64` or an axis of a spectral request."""
    return AskWords(unsafe_from_address=_out(a, which, [n]))


def _write64(dst: AskWords, values: List[Float64]):
    for i in range(len(values)):  # small-loop(a design's words: the door's PACK)
        dst[unsafe_offset=i] = bitcast[DType.uint64](values[i])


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


struct _SegWindow(Movable):
    """A spectral call's window as RUN takes it (signal/window_units.mojo, THE REQUEST): the caller's values or a window
    by its code. The points, their sums and the scale are made on the call's column (lane w778)."""
    var given: List[Float64]
    var request: List[WindowAsk]  # one; in a list, whose storage stays where it is when this struct moves

    def __init__(out self, var given: List[Float64], spec: WinSpec):
        var ask = WindowAsk(given, spec.code, WS_DENSITY, 0)  # (`_set_window` writes the scale's form and the rate)
        ask.count = spec.count
        ask.center_none = 1 if spec.center_none else 0
        ask.sym = spec.sym_for(False)
        ask.p0 = bitcast[DType.uint64](spec.p0)
        ask.p1 = bitcast[DType.uint64](spec.p1)
        self.given = given^
        self.request = List[WindowAsk]()
        self.request.append(ask^)


def _seg_window(w: _Window, spec: WinSpec, nperseg: Int) raises -> _SegWindow:
    """The window of `nperseg` points: `w`'s values, or `spec` with SciPy's refusals (get_window(window, nperseg): the
    periodic window unless its name says otherwise)."""
    if w.kind == 2:
        return _SegWindow(w.values.copy(), spec)
    if w.kind == 3:
        return _SegWindow(_table_values(w, nperseg, False), spec)
    window_check(spec, nperseg, False)
    return _SegWindow(List[Float64](), spec)


def _set_window(a: FnIntPtr, mut job: _Job, mut win: _SegWindow, at: Int, scale: Int, fs: Float64):
    """The program's window: word `at` the request, with its scale's form and the sampling rate. `win` is named after RUN by
    the caller."""
    win.request[0].scale = scale
    win.request[0].fs = bitcast[DType.uint64](fs)
    win.request[0].axes_there = a[unsafe_offset=_A_LENT] != 0  # lane w890: `_out64`'s words, on the device with the call's answers
    job.words[at] = Int64(Int(win.request.unsafe_ptr()))


def _run(a: FnIntPtr, mut job: _Job) raises:
    """RUN: operation 0 of the column's signal table over the program words, each program told which of its arrays are on
    the device (one test for a call of host arrays)."""
    if a[unsafe_offset=_A_PLACES] != 0:
        for at in range(0, len(job.words), SIG_WORDS):  # driver-loop: over the job's programs (one, or one a level or scale)
            job.words[at] = job.words[at] | Int64(a[unsafe_offset=_A_PLACES])
    _ = fn_table_call(a[unsafe_offset=_A_TABLE], SIGNAL_OP_RUN_WORDS, [Int(job.words.unsafe_ptr())], [len(job.words)],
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


comptime _NOT_ONES = "ValueError: sos[:, 3] should be all ones"


def _sections(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """How many sections the request's sos has, by its shape."""
    var s = fn_array(a, q, _A_B, _Q_B, -1)
    var nsec: Int
    if s.rank() == 1 and s.dims[0] == 6:
        nsec = 1
    elif s.rank() == 2 and s.dims[1] == 6:
        nsec = s.dims[0]
    else:
        raise Error("ValueError: sos array must be shape (n_sections, 6), got " + fn_shape_text(s.dims))
    if nsec < 1:
        raise Error("ValueError: sos array must have at least one section")
    return nsec


def _sos(a: FnIntPtr, q: FnIntPtr, mut nsec: Int) raises -> List[Float64]:
    """`_sos` (scipy's _validate_sos)."""
    nsec = _sections(a, q)
    var words = fn_numbers(a[unsafe_offset=_A_B], 6 * nsec)
    for k in range(nsec):  # small-loop(the sections)
        if words[6 * k + 3] != Float64(1):
            raise Error(_NOT_ONES)
    return words^


# lane w1281: a filter's coefficients lent on the device: signal/device/coef_device.mojo makes the tables that the functions
# above make on the host. A GPU column's.


def _tables_there(a: FnIntPtr) -> Bool:
    """Whether the call was lent an array of coefficients: every table is made on the device then."""
    return (a[unsafe_offset=_A_PLACES] & SIG_ON_TABLES) != 0


def _coefs(a: FnIntPtr, q: FnIntPtr, slot: Int, shape_slot: Int, dtype_slot: Int, what: String,
           fname: String) raises -> CoefArray:
    """`_floats`' array where it lies, by its shape."""
    var x = fn_array(a, q, slot, shape_slot, -1)
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal." + fname + ": " + what + " must be one-dimensional, got shape "
                    + fn_shape_text(x.dims))
    return CoefArray(x.address, x.count(), q[unsafe_offset=dtype_slot])


def _ba_there(a: FnIntPtr, q: FnIntPtr, fname: String, steady: Bool, mut made: CoefTables, mut lb: Int,
              mut la: Int) raises:
    """`_ba` on the device, `steady`: with lfilter_zi's table."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var b = _coefs(a, q, _A_B, _Q_B, _Q_DTB, "b", fname)
        var av = _coefs(a, q, _A_A, _Q_A, _Q_DTA, "a", fname)
        if b.count == 0 or av.count == 0:
            raise Error("ValueError: mojolearn.signal." + fname + ": b and a must not be empty")
        lb = b.count
        la = av.count
        var status = coef_ba_tables(_lent_fields(a)[], b, av, steady, made)
        if made.b == 0:
            raise Error("ValueError: BUG: filter coefficient a[0] == 0 not supported yet")
        design_error(status)


def _sos_there(a: FnIntPtr, q: FnIntPtr, steady: Bool, mut made: CoefTables, mut nsec: Int, mut ntaps: Int) raises:
    """`_sos` on the device, `steady`: with sosfilt_zi's table; ntaps: `sig_sos_ntaps`."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        nsec = _sections(a, q)
        var wide = 0
        var facts = coef_sos_words(_lent_fields(a)[], CoefArray(a[unsafe_offset=_A_B], 6 * nsec, q[unsafe_offset=_Q_DTB]), wide)
        if facts.not_one > 0:
            raise Error(_NOT_ONES)
        ntaps = 2 * nsec + 1 - min(facts.short_b, facts.short_a)
        design_error(coef_sos_tables(_lent_fields(a)[], wide, nsec, steady, made))


def _set_tables_there(mut job: _Job, made: CoefTables, denominator: Bool):
    """`_set_tables` of tables on the device."""
    job.words[3] = Int64(made.b)
    job.words[4] = Int64(made.a) if denominator else Int64(0)
    job.words[16] = Int64(made.c)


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


struct _Window(Movable):
    """A window value as the call gives it: TEXT (signal/window_name.mojo `window_named`: a spec, or a window that takes a
    table), VALUES, a NUMBER (Kaiser's beta) or None."""
    var kind: Int  # 0 None, 1 spec, 2 values, 3 a window that takes a table: `table` its TW_*, `values` its parameters
    var spec: WinSpec
    var values: List[Float64]
    var table: Int

    def __init__(out self, kind: Int, spec: WinSpec, var values: List[Float64], table: Int = 0):
        self.kind = kind
        self.spec = spec
        self.values = values^
        self.table = table


def _table_values(w: _Window, length: Int, call_sym: Bool) raises -> List[Float64]:
    """The `length` points of a window that takes a table, made on this library's column."""
    return table_window[not MEMBER_ROUTE_COLUMN_HOST](w.table, length, w.spec.sym_for(call_sym), w.values)


def _window_form(q: FnIntPtr) -> Int:
    """The window's form word (int 78, the union's forms: 0 None, 1 text, 2 number, 3 values): the caller's VALUE
    KIND, never a length or an in-band number (audit P3-F4: the lane read None from a NaN number and from an empty
    list's address 0)."""
    return fn_word_int(q, _Q_WIN_FORM)


def _window(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, fname: String) raises -> _Window:
    """The window param by its form: its TEXT (a name, or a (name, *params) TEXT LIST), its values (a list / an
    array; an empty one stays values), its number (Kaiser's beta: `_window_spec`'s float() branch, NaN included),
    or None."""
    var none = WinSpec(WIN_BOXCAR, Float64(0), Float64(0), 0, False)
    var form = _window_form(q)
    if form == _WIN_TEXT:
        var named = window_named(fn_text(a[unsafe_offset=_A_WIN_TEXT], q[unsafe_offset=_Q_WIN_TEXT]), fname)
        return _Window(3 if named.table != 0 else 1, named.spec, named.given.copy(), named.table)
    if form == _WIN_VALUES:
        return _Window(2, none, fn_numbers(a[unsafe_offset=_A_WIN_VALUES], q[unsafe_offset=_Q_NWIN]))
    if form == _WIN_NUMBER:
        return _Window(1, WinSpec(WIN_KAISER, f[unsafe_offset=_F_WIN], Float64(0), 1, False), List[Float64]())
    return _Window(0, none, List[Float64]())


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
    var made = CoefTables()
    var there = _tables_there(a)
    if there:
        _ba_there(a, q, fname, False, made, lb, la)
    else:
        _ba(a, q, fname, b, av, lb, la)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var fir = la == 1
    var nc = max(lb, la)  # (a[0] is not 0: nothing of a is stripped)
    var states = nc - 1
    var zi_shape = sig.with_axis(states)
    var zi_given = a[unsafe_offset=_A_Y] != 0
    var zi_address = 0
    if zi_given:
        if states == 0:
            raise Error("ValueError: mojolearn.signal.lfilter: a filter of one coefficient has no state; pass "
                        + "zi=None")
        zi_address = _state_in(a, q, zi_shape, fname)
    var y = _out(a, 0, sig.dims.copy())
    var job = _filter_job(SIG_OP_FIR if fir else SIG_OP_IIR, sig, y, sig.n, nc)
    if there:
        _set_tables_there(job, made, not fir)
    else:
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
    var ntaps = 0
    var sos = List[Float64]()
    var made = CoefTables()
    var there = _tables_there(a)
    if there:
        _sos_there(a, q, False, made, nsec, ntaps)
    else:
        sos = _sos(a, q, nsec)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var zi_shape = List[Int]()
    zi_shape.append(nsec)
    var per = sig.with_axis(2)
    for i in range(len(per)):  # small-loop(the shape words)
        zi_shape.append(per[i])
    var zi_given = a[unsafe_offset=_A_Y] != 0
    var zi_address = 0
    if zi_given:
        zi_address = _state_in(a, q, zi_shape, fname)
    var y = _out(a, 0, sig.dims.copy())
    var job = _filter_job(SIG_OP_SOS, sig, y, sig.n, nsec)
    if there:
        _set_tables_there(job, made, False)
    else:
        _set_tables(job, _f32(sos), List[Float32](), List[Float32]())
    if zi_given:
        job.words[5] = Int64(zi_address)
        job.words[6] = Int64(_out(a, 1, zi_shape^))
    _run(a, job)


def _edge(q: FnIntPtr, padtype: Int, ntaps: Int, n: Int, fname: String) raises -> Int:
    """`_edge`: padlen read only when padtype is not None; the decision is `sig_pad_edge`."""
    var has_padlen = padtype != PAD_NONE and fn_given(q, _Q_PADLEN_GIVEN)
    var given = q[unsafe_offset=_Q_PADLEN] if has_padlen else 0
    return sig_pad_edge(padtype, has_padlen, given, ntaps, n, fname)


def _padtype(q: FnIntPtr) -> Int:
    return PAD_NONE if q[unsafe_offset=_Q_PADTYPE] == -1 else q[unsafe_offset=_Q_PADTYPE]


def _filtfilt(a: FnIntPtr, q: FnIntPtr) raises:
    """`_filtfilt`: method 'pad' (irlen is not read, as scipy's 'pad'), or (lane w671, T6) 'gust': Gustafsson's
    initial conditions (signal/gust.mojo; padtype and padlen not read, as SciPy's)."""
    var fname = String("filtfilt")
    var b = List[Float64]()
    var av = List[Float64]()
    var lb = 0
    var la = 0
    var gust = q[unsafe_offset=_Q_METHOD] == 1
    var made = CoefTables()
    var there = _tables_there(a)
    if there:
        _ba_there(a, q, fname, not gust, made, lb, la)
    else:
        _ba(a, q, fname, b, av, lb, la)
    var nc = max(lb, la)  # (a[0] is not 0: nothing of a is stripped)
    if gust:
        _filtfilt_gust(a, q, b, av, made, nc, fname)
        return
    var padtype = _padtype(q)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var edge = _edge(q, padtype, nc, sig.n, fname)
    var zi = List[Float64]()
    if not there:
        zi = lfilter_zi_design(b, av)
    var y = _out(a, 0, sig.dims.copy())
    var job = _filter_job(SIG_OP_FILTFILT, sig, y, sig.n, nc)
    job.words[12] = Int64(edge)
    job.words[13] = Int64(padtype)
    if there:
        _set_tables_there(job, made, True)
    else:
        _set_tables(job, _f32(b), _f32(av), _f32(zi))
    _run(a, job)


def _filtfilt_gust(a: FnIntPtr, q: FnIntPtr, b: List[Float64], av: List[Float64], made: CoefTables, nc: Int,
                   fname: String) raises:
    """filtfilt(method='gust') (lane w671) of the filter b, av, or `made` of nc coefficients on the device: one FILTFILT
    program with p2 = 1 (signal/sig_plan.mojo); the tables P and W
    (signal/gust.mojo, once per call) and the lines (signal/sig_body.mojo `gust_line`) are both made on the call's
    column. irlen by its absent-value flag (int 74; its word 59)."""
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var has_irlen = fn_given(q, _Q_LEVEL_GIVEN)
    var irlen = q[unsafe_offset=_Q_LEVEL] if has_irlen else 0
    if has_irlen and irlen < 1:
        raise Error("ValueError: mojolearn.signal.filtfilt: irlen must be a positive integer, got " + String(irlen))
    var y = _out(a, 0, sig.dims.copy())
    if sig.outer * sig.n * sig.inner == 0:
        return  # audit w671a: an empty signal answers an empty array of its shape, as SciPy's _filtfilt_gust
    var job = _filter_job(SIG_OP_FILTFILT, sig, y, sig.n, nc)
    job.words[14] = Int64(1)  # the Gustafsson form
    # the filter's float64 words, b then a (nc each): RUN makes the tables from them on its column (lane w705b)
    var coef = b.copy()
    coef.extend(av.copy())
    if made.b != 0:
        _set_tables_there(job, made, True)
        job.words[22] = Int64(made.norm)
    else:
        _set_tables(job, _f32(b), _f32(av), List[Float32]())
        job.words[22] = Int64(Int(coef.unsafe_ptr()))
    job.words[21] = Int64(gust_m(sig.n, has_irlen, irlen))
    _run(a, job)
    _ = len(coef)  # read by RUN


def _sosfiltfilt(a: FnIntPtr, q: FnIntPtr) raises:
    """`_sosfiltfilt`."""
    var fname = String("sosfiltfilt")
    var nsec = 0
    var ntaps = 0
    var sos = List[Float64]()
    var made = CoefTables()
    var there = _tables_there(a)
    if there:
        _sos_there(a, q, True, made, nsec, ntaps)
    else:
        sos = _sos(a, q, nsec)
        ntaps = sig_sos_ntaps(sos, nsec)
    var padtype = _padtype(q)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var edge = _edge(q, padtype, ntaps, sig.n, fname)
    var zi = List[Float64]()
    if not there:
        zi = sosfilt_zi_design(sos, nsec)
    var y = _out(a, 0, sig.dims.copy())
    var job = _filter_job(SIG_OP_SOSFILTFILT, sig, y, sig.n, nsec)
    job.words[12] = Int64(edge)
    job.words[13] = Int64(padtype)
    if there:
        _set_tables_there(job, made, False)
    else:
        _set_tables(job, _f32(sos), List[Float32](), _f32(zi))
    _run(a, job)


def _constant_mode(q: FnIntPtr, f: FnF64Ptr, fname: String) raises:
    """`_constant_mode`: the 'constant' extension (the schema refuses another spelling) with a zero value only: a
    given cval (its absent-value flag, int 77) that is not 0 is refused, NaN included (Python: nan != 0)."""
    if fn_given(q, _Q_CVAL_GIVEN) and f[unsafe_offset=_F_CVAL] != Float64(0):
        raise Error("ValueError: mojolearn.signal." + fname + ": only cval=0 is available")


def _upfirdn(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_upfirdn`."""
    var fname = String("upfirdn")
    var taps = _coefs(a, q, _A_B, _Q_B, _Q_DTB, "h", fname)
    if taps.count == 0:
        raise Error("ValueError: h must be 1-D with non-zero length")
    var up = q[unsafe_offset=_Q_UP]
    var down = q[unsafe_offset=_Q_DOWN]
    if up < 1 or down < 1:
        raise Error("ValueError: Both up and down must be >= 1")
    _constant_mode(q, f, fname)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var n_out = sig_output_len(taps.count, sig.n, up, down)
    var y = _out(a, 0, sig.with_axis(n_out))
    var job = _filter_job(SIG_OP_UPFIRDN, sig, y, n_out, taps.count)
    job.words[12] = Int64(up)
    job.words[13] = Int64(down)
    if _tables_there(a):
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            job.words[3] = Int64(coef_taps(_lent_fields(a)[], taps))
    else:
        _set_tables(job, _f32(fn_numbers(taps.address, taps.count)), List[Float32](), List[Float32]())
    _run(a, job)


def _resample_poly(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_resample_poly`: window values are the FIR itself (scipy: a list or an array); a spec designs it."""
    var fname = String("resample_poly")
    var up = q[unsafe_offset=_Q_UP]
    var down = q[unsafe_offset=_Q_DOWN]
    if up < 1 or down < 1:
        raise Error("ValueError: up and down must be >= 1")
    _constant_mode(q, f, fname)
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    # scipy reads the window only when the rates do not reduce to 1 / 1 (the door's :643-655): its form decides
    # whether it is the FIR itself (a list / an array); it is parsed only when read (audit P3-F4: the lane parsed
    # it always, so an unknown window name was refused for up == down, where Python returns the copy)
    var given_fir = _window_form(q) == _WIN_VALUES
    var fir = List[Float64]()
    if not sig_resample_identity(up, down):
        var w = _window(a, q, f, fname)
        if given_fir:
            fir = w.values.copy()
        else:  # scipy's firwin(20 r + 1, 1 / r, window), r the larger reduced rate
            var rate = max(up, down) // sig_gcd(up, down)
            fir = _lowpass_taps(a, 20 * rate + 1, 1.0 / Float64(rate), w, fname)
    var plan = sig_resample_plan(up, down, sig.n, fir, fname)
    var y = _out(a, 0, sig.with_axis(plan.n_out))
    var job = _filter_job(SIG_OP_UPFIRDN, sig, y, plan.n_out, len(plan.h))
    job.words[12] = Int64(plan.up)
    job.words[13] = Int64(plan.down)
    job.words[14] = Int64(plan.r)
    job.words[15] = Int64(plan.pre)
    _set_tables(job, _f32(plan.h), List[Float32](), List[Float32]())
    _run(a, job)


def _decimate(a: FnIntPtr, q: FnIntPtr) raises:
    """scipy.signal.decimate (lane w752b): word `_Q_DOWN` q, `_Q_N` n (its flag: given), `_Q_METHOD` ftype (0 iir, 1
    fir), `_Q_PADDED` zero_phase. 'iir' filters by the Chebyshev sections cheby1(8, 0.05, 0.8 / q), forward and backward
    or once and answers every q-th sample, one program of the column; 'fir' makes only the samples kept, by
    firwin(20 q + 1, 1 / q)."""
    var fname = String("decimate")
    var down = q[unsafe_offset=_Q_DOWN]
    if down < 1:
        raise Error("ValueError: mojolearn.signal.decimate: q must be a positive integer, got " + String(down))
    var given = fn_given(q, _Q_N_GIVEN)
    var zero_phase = q[unsafe_offset=_Q_PADDED] != 0
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var n_out = (sig.n + down - 1) // down
    if q[unsafe_offset=_Q_METHOD] == 1:
        var order = q[unsafe_offset=_Q_N] if given else 20 * down
        if order < 0:
            raise Error("ValueError: mojolearn.signal.decimate: n must not be negative, got " + String(order))
        var w = _Window(1, WinSpec(WIN_HAMMING, Float64(0), Float64(0), 0, False), List[Float64]())
        var h = _lowpass_taps(a, order + 1, 1.0 / Float64(down), w, fname)
        var y = _out(a, 0, sig.with_axis(n_out))
        if zero_phase:
            var plan = sig_resample_plan(1, down, sig.n, h, fname)
            var job = _filter_job(SIG_OP_UPFIRDN, sig, y, plan.n_out, len(plan.h))
            job.words[12] = Int64(plan.up)
            job.words[13] = Int64(plan.down)
            job.words[14] = Int64(plan.r)
            job.words[15] = Int64(plan.pre)
            _set_tables(job, _f32(plan.h), List[Float32](), List[Float32]())
            _run(a, job)
            return
        var job = _filter_job(SIG_OP_UPFIRDN, sig, y, n_out, len(h))
        job.words[12] = Int64(1)
        job.words[13] = Int64(down)
        _set_tables(job, _f32(h), List[Float32](), List[Float32]())
        _run(a, job)
        return
    var order = q[unsafe_offset=_Q_N] if given else 8
    var design = iir_design(order, [0.8 / Float64(down)], 0.05, Float64(0), BT_LOWPASS, False, FT_CHEBY1, Float64(0), False)
    var sos = zpk2sos(design)
    var nsec = len(sos) // 6
    var y = _out(a, 0, sig.with_axis(n_out))
    if zero_phase:
        var edge = sig_pad_edge(PAD_ODD, False, 0, sig_sos_ntaps(sos, nsec), sig.n, fname)
        var zi = sosfilt_zi_design(sos, nsec)
        var job = _filter_job(SIG_OP_SOSFILTFILT, sig, y, n_out, nsec)
        job.words[12] = Int64(edge)
        job.words[13] = Int64(PAD_ODD)
        job.words[23] = Int64(down)
        _set_tables(job, _f32(sos), List[Float32](), _f32(zi))
        _run(a, job)
    else:
        var job = _filter_job(SIG_OP_SOS, sig, y, n_out, nsec)
        job.words[23] = Int64(down)
        _set_tables(job, _f32(sos), List[Float32](), List[Float32]())
        _run(a, job)


# ---------------------------------------------------------------- the designs (SIG_OP_DESIGN programs on the column)


struct _Design(Movable):
    var words: List[Int64]
    var status: List[Int64]
    var input: List[Float64]
    var dst_words: List[UInt64]

    def __init__(out self):
        self.words = List[Int64]()
        self.status = List[Int64](length=1, fill=Int64(0))
        self.input = List[Float64]()
        self.dst_words = List[UInt64]()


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
    _ = fn_table_call(a[unsafe_offset=_A_TABLE], SIGNAL_OP_RUN_WORDS, [Int(d.words.unsafe_ptr())], [len(d.words)], List[Float64]())
    design_error(Int(d.status[0]))


def _design_out(a: FnIntPtr, mut d: _Design, n: Int) raises:
    """The design's answer is field 0, `n` float64 words, where the call's answers lie."""
    d.words[2] = Int64(_out(a, 0, [n]))
    if a[unsafe_offset=_A_LENT] != 0:
        d.words[0] = d.words[0] | Int64(SIG_ON_ANSWER)


def _put_part(a: FnIntPtr, words: List[UInt64], room: Int, at: Int, which: Int, var shape: List[Int], count: Int,
              last: Bool) raises:
    """Field `which`, the `count` float64 words from word `at` of a design's own: those of `words`, or, where `room` is not 0,
    those at that device address, copied there and published. `last`: the call's last field, which waits."""
    var dst = _out(a, which, shape^)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if room != 0:
            device_words_copy(sequence_ctx(), dst, room + 8 * at, count, FN_F64, last)
            return
    var to = AskWords(unsafe_from_address=dst)
    for i in range(count):  # small-loop(a filter's few numbers: the door's PACK)
        to[unsafe_offset=i] = words[at + i]


def _get_window(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_get_window`: float64 (Nx,)."""
    var fname = String("get_window")
    var nx = q[unsafe_offset=_Q_N]
    # Nx >= 1 is the schema's (signal.json get_window Nx `min`, SciPy 1.18.1's words with Python's repr, so Nx=False
    # reads as SciPy prints it; audit w678a: the entry's second check of it removed), before any window word
    var w = _window(a, q, f, fname)
    if w.kind == 3:
        # (a window that takes a table has its points in host memory: a host field, whatever the caller keeps)
        var made = _table_values(w, nx, q[unsafe_offset=_Q_FFTBINS] == 0)
        _write64(AskWords(unsafe_from_address=_out_here(a, 0, [nx])), made)
        return
    var spec = _window_spec_only(w, fname)
    var sym = spec.sym_for(q[unsafe_offset=_Q_FFTBINS] == 0)  # a name's suffix overrides fftbins, as SciPy's (lane w671)
    window_check(spec, nx, sym)
    var d = _design_program(DS_WINDOW, nx)
    _design_window_words(d, spec)
    d.words[15] = Int64(1 if sym else 0)
    _design_out(a, d, nx)
    _design_run(a, d)


def _firwin(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_firwin`: float64 (numtaps,)."""
    var fname = String("firwin")
    var numtaps = q[unsafe_offset=_Q_N]
    var cutoff = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
    # fs and width by their absent-value flags (ints 75, 76): a NaN given is Python's NaN (fs: refused below as the
    # door refuses it), never None (audit P3-F4: the lane read NaN as None)
    var fs = f[unsafe_offset=_F_FS] if fn_given(q, _Q_FS_GIVEN) else Float64(2)
    if not (fs > Float64(0)):
        raise Error("ValueError: mojolearn.signal.firwin: fs must be positive")
    var nyq = Float64(0.5) * fs
    var cut = sig_firwin_cut(cutoff, fs)
    var w: _Window
    if fn_given(q, _Q_WIDTH_GIVEN):
        var atten = kaiser_atten(numtaps, f[unsafe_offset=_F_WIDTH] / nyq)
        w = _Window(1, WinSpec(WIN_KAISER, kaiser_beta(atten), Float64(0), 1, False), List[Float64]())
    else:
        w = _window(a, q, f, fname)
    var spec = _window_spec_only(w, fname)
    var named = fn_word_int(q, _Q_PZ_FORM) == 1  # a spelling, else an int / bool's truth
    var pz = fn_word_int(q, _Q_PASS_ZERO)
    var pass_zero: Bool
    if not named:
        pass_zero = pz != 0
    elif pz == _PZ_LOWPASS or pz == _PZ_BANDSTOP:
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
        raise Error("RuntimeError: mojolearn core: signal function entry: pass_zero code " + String(pz))
    var d = _firwin_program(numtaps, cut, pass_zero, w, spec, q[unsafe_offset=_Q_SCALE] != 0)
    _design_out(a, d, numtaps)
    _design_run(a, d)


def _firwin_program(numtaps: Int, cut: List[Float64], pass_zero: Bool, w: _Window, var spec: WinSpec,
                    scale: Bool) raises -> _Design:
    """firwin's program, its cutoffs over fs / 2; the caller sets the output's address (word 2) and runs it."""
    var edges = firwin_edges(numtaps, cut, pass_zero)
    # SciPy's firwin takes get_window(window, numtaps, fftbins=False): symmetric unless the name says '_periodic'
    # (lane w671; the design's word 21, 0 symmetric, so every existing program keeps its words)
    var sym = spec.sym_for(True)
    window_check(spec, numtaps, sym)
    var ne = len(edges)
    if w.kind == 3:
        # a window that takes a table: its points follow the edges (lane w783)
        edges.extend(_table_values(w, numtaps, True))
        spec = WinSpec(WIN_GIVEN, Float64(0), Float64(0), 0, False)
    var d = _design_program(DS_FIRWIN, numtaps)
    _design_window_words(d, spec)
    d.words[15] = Int64(1 if scale else 0)
    d.words[21] = Int64(0 if sym else 1)
    _design_input(d, edges^)
    d.words[9] = Int64(ne)
    return d^


def _lowpass_taps(a: FnIntPtr, numtaps: Int, cut: Float64, w: _Window, fname: String) raises -> List[Float64]:
    """firwin(numtaps, cut, window), made by the same program on this library's column (lane w783): resample_poly's and
    decimate's own filter. The taps come back as a coefficient table, as a caller's own taps are given."""
    var d = _firwin_program(numtaps, [cut], True, w, _window_spec_only(w, fname), True)
    var taps = List[Float64](length=numtaps, fill=Float64(0))
    d.words[2] = Int64(Int(taps.unsafe_ptr()))
    _design_run(a, d)
    _ = len(taps)  # written by RUN
    return taps^


def _iirfilter(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, ftype: Int) raises:
    """`_iirfilter` (butter, cheby1, cheby2) and `_iir_pack`: output 'ba' -> b (field 0), a (1); 'zpk' -> z (2),
    p (3) complex128 vectors and k (4, a rank-0 float64); 'sos' -> sos (5)."""
    var fname = String("butter") if ftype == FT_BUTTER else (String("cheby1") if ftype == FT_CHEBY1 else String("cheby2"))
    var order = q[unsafe_offset=_Q_N]
    var wn = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
    var rp = f[unsafe_offset=_F_RP] if ftype == FT_CHEBY1 else Float64(0)
    var rs = f[unsafe_offset=_F_RS] if ftype == FT_CHEBY2 else Float64(0)
    var btype = q[unsafe_offset=_Q_BTYPE]
    var analog = q[unsafe_offset=_Q_ANALOG] != 0
    var form = q[unsafe_offset=_Q_OUTPUT]
    if analog and form == IIR_SOS:
        raise Error("ValueError: mojolearn.signal." + fname + ": analog=True with output='sos' is not available; use "
                    + "output='zpk' or output='ba'")
    var has_fs = fn_given(q, _Q_FS_GIVEN)  # fs's absent-value flag (int 75): a NaN given is Python's NaN
    var fs = f[unsafe_offset=_F_FS] if has_fs else Float64(0)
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
    # where the answer stays on the device the design's words do: the first ones, which count the others, come home
    var room = 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if a[unsafe_offset=_A_LENT] != 0:
            room = _lent_fields(a)[].room(2 * count)
            d.words[0] = d.words[0] | Int64(SIG_ON_ANSWER)
            d.words[2] = Int64(room)
    if room == 0:
        d.dst_words = List[UInt64](length=count, fill=0)
        d.words[2] = Int64(Int(d.dst_words.unsafe_ptr()))
    _design_run(a, d)
    var w = List[UInt64]()
    swap(w, d.dst_words)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if room != 0:
            w = words_home[DType.uint64](room, min(count, 3))
    if form == IIR_ZPK:
        # Python returns z and p as lists of Python complex numbers (float64 parts, the door's `_iir_pack`
        # :721-730): complex128 fields of (nz,) / (np,) (audit P3-F4: the lane wrote float64 (n, 2) pairs)
        var nz = Int(w[1])
        var np = Int(w[2])
        _put_part(a, w, room, 4, 2, [nz], 2 * nz, False)
        _put_part(a, w, room, 4 + 2 * nz, 3, [np], 2 * np, False)
        _put_part(a, w, room, 3, 4, List[Int](), 1, True)
        return
    if form == IIR_BA:
        var lb = Int(w[1])
        var la = Int(w[2])
        _put_part(a, w, room, 3, 0, [lb], lb, False)
        _put_part(a, w, room, 3 + lb, 1, [la], la, True)
        return
    var nsec = Int(w[1])
    _put_part(a, w, room, 2, 5, [nsec, 6], 6 * nsec, True)


comptime _NO_STATE = "ValueError: mojolearn.signal.lfilter_zi: a filter whose b and a have one coefficient has no state"


def _lfilter_zi_there(a: FnIntPtr, q: FnIntPtr, fname: String) raises:
    """`_lfilter_zi` of b or a on the device (lane w1281): how many zeros a begins with comes home, for the answer's length."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var b = _coefs(a, q, _A_B, _Q_B, _Q_DTB, "b", fname)
        var av = _coefs(a, q, _A_A, _Q_A, _Q_DTA, "a", fname)
        var wide = 0
        var lead = coef_ba_lead(_lent_fields(a)[], b, av, wide) if av.count > 0 else 0
        if lead == av.count:
            raise Error("ValueError: There must be at least one nonzero `a` coefficient.")
        var states = max(av.count - lead, b.count) - 1
        if states == 0:
            raise Error(_NO_STATE)
        var dst = _out(a, 0, [states])
        design_error(coef_steady(_lent_fields(a)[], wide, b.count, av.count, dst))
        coef_answered(dst, states, FN_F64)


def _lfilter_zi(a: FnIntPtr, q: FnIntPtr) raises:
    """`_lfilter_zi`: float64 (max(len(a), len(b)) - 1,)."""
    var fname = String("lfilter_zi")
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if _tables_there(a):
            _lfilter_zi_there(a, q, fname)
            return
    var b = _floats(a, q, _A_B, _Q_B, "b", fname)
    var av = _floats(a, q, _A_A, _Q_A, "a", fname)
    var big_l = lfilter_zi_states(b, av)
    if big_l == 0:
        raise Error(_NO_STATE)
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
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if _tables_there(a):  # lane w1281
            nsec = _sections(a, q)
            var wide = 0
            var array = CoefArray(a[unsafe_offset=_A_B], 6 * nsec, q[unsafe_offset=_Q_DTB])
            var facts = coef_sos_words(_lent_fields(a)[], array, wide)
            if facts.not_one > 0:
                raise Error(_NOT_ONES)
            var dst = _out(a, 0, [nsec, 2])
            design_error(coef_sos_steady(_lent_fields(a)[], wide, nsec, dst))
            coef_answered(dst, 2 * nsec, FN_F64)
            return
    var sos = _sos(a, q, nsec)
    var d = _design_program(DS_SOSFILT_ZI, 2 * nsec)
    d.words[12] = Int64(nsec)
    _design_input(d, sos^)
    d.words[2] = Int64(_out(a, 0, [nsec, 2]))
    _design_run(a, d)


# ---------------------------------------------------------------- spectral density


def _detrend(q: FnIntPtr, fname: String) raises -> Int:
    """`_detrend` over the schema's code: None / False none, 'constant' / 'linear'; True (and any other value,
    which the schema refuses in the same words) a callable's refusal."""
    var code = q[unsafe_offset=_Q_DETREND]
    if code == 0:
        return SIG_DETREND_NONE
    if code == 11:
        return SIG_DETREND_CONSTANT
    if code == 12:
        return SIG_DETREND_LINEAR
    raise Error("TypeError: mojolearn.signal." + fname + ": detrend must be 'constant', 'linear' or False; a "
                + "callable detrend is not available")


def _average(q: FnIntPtr) -> Int:
    """lane w678: welch / csd's `average`, the schema's code (0 'mean', 1 'median'; any other spelling refused there
    in SciPy's words) as the program's word 19 (signal/sig_plan.mojo SIG_AVG_*). 'median' was refused here."""
    if q[unsafe_offset=_Q_AVERAGE] == 1:
        return SIG_AVG_MEDIAN
    return SIG_AVG_MEAN


def _median_bias(nseg: Int) -> Float32:
    """lane w678: SciPy's `_median_bias(n)` (scipy/signal/_spectral_py.py :2464-2489, SciPy 1.18.1), the bias of the
    median of nseg periodograms relative to their mean: 1 + sum_{i=1}^{(n-1)//2} (1 / (2 i + 1) - 1 / (2 i)), in
    float64 (IEEE divisions and sums only, the terms ascending: the same word on every host), rounded once to the
    float32 word both columns divide by. Once per median call (O(nseg) here, nothing per bin)."""
    var s = Float64(0)
    for i in range(1, (nseg - 1) // 2 + 1):  # small-loop(the bias's terms: once per call)
        var ii = Float64(2 * i)
        s = s + (Float64(1) / (ii + Float64(1)) - Float64(1) / ii)
    return Float32(Float64(1) + s)


def _opt(q: FnIntPtr, slot: Int) -> Bool:
    """Whether the int at `slot` (43 Nx / nperseg, 44 noverlap, 45 nfft) was given: its absent-value flag (ints 71,
    72, 73; audit P3-F4: the lane packed None as -2**63 in the slot itself, which a caller could give)."""
    if slot == _Q_N:
        return fn_given(q, _Q_N_GIVEN)
    if slot == _Q_NOVERLAP:
        return fn_given(q, _Q_NOVERLAP_GIVEN)
    return fn_given(q, _Q_NFFT_GIVEN)


struct _Seg(Movable):
    var win: _SegWindow
    var nperseg: Int
    var noverlap: Int
    var nfft: Int

    def __init__(out self, var win: _SegWindow, nperseg: Int, noverlap: Int, nfft: Int):
        self.win = win^
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.nfft = nfft


def _empty_out(a: FnIntPtr, sig: _Sig, fields: Int) raises -> Bool:
    """lane w671 (T6): an empty signal answers empty arrays of its shape, one per field, as SciPy's spectral functions
    do (scipy/signal/_spectral_py.py :486-487, :888-889, :2183-2184); True when it did."""
    if sig.outer * sig.n * sig.inner != 0:
        return False
    for k in range(fields):  # small-loop(the call's output fields)
        _ = _out(a, k, sig.dims.copy())
    return True


def _seg_params(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, n: Int, overlap_div: Int, fname: String) raises -> _Seg:
    """`_seg_params`: the window (given values, or the spec, periodic, of nperseg points), nperseg, noverlap, nfft."""
    var w = _window(a, q, f, fname)
    var spec = w.spec
    var nperseg: Int
    if w.kind == 2:
        nperseg = len(w.values)
        if nperseg == 0:
            raise Error("ValueError: window must not be empty")
        if _opt(q, _Q_N) and q[unsafe_offset=_Q_N] != nperseg:
            raise Error("ValueError: value specified for nperseg is different from length of window")
        if n < nperseg:
            raise Error("ValueError: window is longer than input signal")
    else:
        var has_nperseg = _opt(q, _Q_N)
        nperseg = sig_seg_nperseg(has_nperseg, q[unsafe_offset=_Q_N] if has_nperseg else 0, n)
        var asked = q[unsafe_offset=_Q_N] if has_nperseg else 256
        if asked > n:
            # lane w671 (T6): SciPy's UserWarning when nperseg is cut to the signal's length, its words, once per
            # call (category 1): welch / csd's (scipy/signal/_spectral_py.py csd :897-900), stft / spectrogram's
            # (`_triage_segments` :2443-2447)
            if fname == "welch" or fname == "csd":
                _fields_at(a)[].notice(1, "nperseg=" + String(asked) + " is greater than signal length max(len(x), "
                                       + "len(y)) = " + String(n) + ", using nperseg = " + String(n))
            else:
                _fields_at(a)[].notice(1, "nperseg = " + String(asked) + " is greater than input length  = "
                                       + String(n) + ", using nperseg = " + String(n))
        spec = _window_spec_only(w, fname)
    var win = _seg_window(w, spec, nperseg)
    var has_noverlap = _opt(q, _Q_NOVERLAP)
    var has_nfft = _opt(q, _Q_NFFT)
    var seg = sig_seg_finish(nperseg, has_noverlap, q[unsafe_offset=_Q_NOVERLAP] if has_noverlap else 0, has_nfft,
                             q[unsafe_offset=_Q_NFFT] if has_nfft else 0, overlap_div, fname)
    return _Seg(win^, nperseg, seg.noverlap, seg.nfft)


def _kept_spectra(a: FnIntPtr, lines: Int, nseg: Int, keep: Int) raises -> Int:
    """The field "spectra" of a call that asks for it (word `_Q_KEEP`; welch, periodogram, spectrogram and csd, the mean over
    the segments): the transforms of the windowed segments before any scale, complex64 (lines, segments, frequencies),
    the lines in C order of the signal's other axes; csd's y follow its x. Its address. A call that does not ask has no
    such field and RUN keeps them for itself. A median over three segments or more writes over them: such a call answers
    what it answers unasked, without the field (it has no derivative to read them: a recording Session's call is one)."""
    return _out_named(a, String("spectra"), FN_C64, [lines, nseg, keep])


def _welch_run(a: FnIntPtr, sig: _Sig, fs: Float64, mut win: _SegWindow, nperseg: Int, nseg: Int, step: Int, nfft: Int,
               detrend: Int, onesided: Bool, density: Bool, average: Int, kept: Bool) raises:
    """`_welch_job`: f (sized 0, float64 rfftfreq / fftfreq) and Pxx (sized 1, float32, the signal's shape with
    the axis of the kept frequencies). `average` (lane w678): SIG_AVG_MEAN (periodogram's one segment) or
    SIG_AVG_MEDIAN, with its bias in word 20. `kept`: `_kept_spectra`."""
    var keep = nfft // 2 + 1 if onesided else nfft
    win.request[0].axis0 = frequency_axis(_out64(a, 0, keep), nfft, keep, onesided, fs)
    var y = _out(a, 1, sig.with_axis(keep))
    var job = _filter_job(SIG_OP_WELCH, sig, y, keep, nseg)
    job.words[12] = Int64(nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(nfft)
    job.words[15] = Int64(detrend)
    job.words[17] = Int64(1 if onesided else 0)
    job.words[19] = Int64(average)
    if average == SIG_AVG_MEDIAN:
        job.words[20] = Int64(Int(bitcast[DType.uint32](_median_bias(nseg))))
    elif kept:
        job.words[6] = Int64(_kept_spectra(a, sig.outer * sig.inner, nseg, keep))
    _set_window(a, job, win, 16, WS_DENSITY if density else WS_SPECTRUM, fs)
    _run(a, job)
    _ = len(win.request)  # read by RUN


def _welch(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_welch`."""
    var fname = String("welch")
    var average = _average(q)
    var fs = f[unsafe_offset=_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[unsafe_offset=_Q_ONESIDED] != 0
    var density = q[unsafe_offset=_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    if _empty_out(a, sig, 2):
        return
    var sp = _seg_params(a, q, f, sig.n, 2, fname)
    var step = sp.nperseg - sp.noverlap
    var nseg = (sig.n - sp.noverlap) // step
    if nseg <= 2:
        average = SIG_AVG_MEAN  # the median of one or two values is their mean (its bias is 1): the mean's one pass
    _welch_run(a, sig, fs, sp.win, sp.nperseg, nseg, step, sp.nfft, detrend, onesided, density, average,
               q[unsafe_offset=_Q_KEEP] != 0)


def _periodogram(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_periodogram`: one Welch segment (window None is the boxcar)."""
    var fname = String("periodogram")
    var fs = f[unsafe_offset=_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[unsafe_offset=_Q_ONESIDED] != 0
    var density = q[unsafe_offset=_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    if _empty_out(a, sig, 2):
        return
    var n = sig.n
    var nperseg = n
    var nfft = n
    if _opt(q, _Q_NFFT):
        var given = q[unsafe_offset=_Q_NFFT]
        if given < 1:
            raise Error("ValueError: mojolearn.signal.periodogram: nfft must be a positive integer")
        nfft = given
        if given < n:
            nperseg = given
    var w = _window(a, q, f, fname)
    if w.kind == 2 and len(w.values) != nperseg:
        raise Error("ValueError: the size of the window must be the same size of the input on the specified axis")
    var spec = WinSpec(WIN_BOXCAR, Float64(0), Float64(0), 0, False)  # window=None is the boxcar
    if w.kind == 1:
        spec = w.spec
    var win = _seg_window(w, spec, nperseg)
    _welch_run(a, sig, fs, win, nperseg, 1, nperseg, nfft, detrend, onesided, density, SIG_AVG_MEAN,
               q[unsafe_offset=_Q_KEEP] != 0)


def _segments_run(a: FnIntPtr, op: Int, sig: _Sig, mut sp: _Seg, nseg: Int, step: Int, onesided: Bool, scale: Int,
                  fs: Float64, mode: Int, edge: Int, padtype: Int, n_tot: Int, detrend: Int, complex: Bool, which: Int,
                  kept: Bool = False) raises:
    """`_segments_out`: the STFT program and its output (field `which`): the signal's shape with the axis of the kept
    frequencies, the segments last; complex: a complex64 field of that logical shape (the door's `_complex_array`
    view of the same float32 pair words, :1204-1208), the kernel writing its (re, im) words in place."""
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    var shape = sig.with_axis(keep)
    shape.append(nseg)  # `complex` names the field's dtype (the schema's), not its shape: the words are the same
    var y = _out(a, which, shape^)
    var job = _filter_job(op, sig, y, keep, nseg)
    job.words[12] = Int64(sp.nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(sp.nfft)
    job.words[15] = Int64(detrend)
    job.words[17] = Int64(1 if onesided else 0)
    job.words[19] = Int64(mode)
    job.words[20] = Int64(edge)
    job.words[21] = Int64(padtype)
    job.words[22] = Int64(n_tot)
    if kept:
        job.words[6] = Int64(_kept_spectra(a, sig.outer * sig.inner, nseg, keep))
    _set_window(a, job, sp.win, 16, scale, fs)
    _run(a, job)
    _ = len(sp.win.request)  # read by RUN


def _stft(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_stft` -> f (field 0), t (1), Zxx (2: complex64)."""
    var fname = String("stft")
    var fs = f[unsafe_offset=_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[unsafe_offset=_Q_ONESIDED] != 0
    var padtype = PAD_NONE if q[unsafe_offset=_Q_BOUNDARY] == -1 else q[unsafe_offset=_Q_BOUNDARY]
    var padded = q[unsafe_offset=_Q_PADDED] != 0
    var psd = q[unsafe_offset=_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    if _empty_out(a, sig, 3):
        return
    var sp = _seg_params(a, q, f, sig.n, 2, fname)
    if detrend != SIG_DETREND_NONE and padtype != PAD_NONE:
        raise Error("ValueError: mojolearn.signal.stft: detrend is available with boundary=None only")
    var step = sp.nperseg - sp.noverlap
    var geo = sig_stft_geometry(sig.n, sp.nperseg, sp.noverlap, padtype, padded)
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    sp.win.request[0].axis0 = frequency_axis(_out64(a, 0, keep), sp.nfft, keep, onesided, fs)
    var half = Float64(sp.nperseg) * Float64(0.5)
    sp.win.request[0].axis1 = segment_axis(_out64(a, 1, geo.nseg), geo.nseg, half, step,
                                           half / fs if padtype != PAD_NONE else Float64(0), fs)
    _segments_run(a, SIG_OP_STFT, sig, sp, geo.nseg, step, onesided, WS_STFT_PSD if psd else WS_STFT_SPECTRUM, fs,
                  SIG_STFT_COMPLEX, geo.edge, padtype, geo.n_tot, detrend, True, 2)


def _spectrogram(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_spectrogram` -> f (0), t (1), Sxx (2); mode 'psd' (the others are refused at the row)."""
    var fname = String("spectrogram")
    var fs = f[unsafe_offset=_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[unsafe_offset=_Q_ONESIDED] != 0
    var density = q[unsafe_offset=_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    if _empty_out(a, sig, 3):
        return
    var sp = _seg_params(a, q, f, sig.n, 8, fname)
    var step = sp.nperseg - sp.noverlap
    var nseg = (sig.n - sp.noverlap) // step
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    sp.win.request[0].axis0 = frequency_axis(_out64(a, 0, keep), sp.nfft, keep, onesided, fs)
    sp.win.request[0].axis1 = segment_axis(_out64(a, 1, nseg), nseg, Float64(sp.nperseg) * Float64(0.5), step,
                                           Float64(0), fs)
    _segments_run(a, SIG_OP_STFT, sig, sp, nseg, step, onesided, WS_DENSITY if density else WS_SPECTRUM, fs,
                  SIG_STFT_PSD, 0, PAD_NONE, sig.n, detrend, False, 2, q[unsafe_offset=_Q_KEEP] != 0)


def _csd(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_csd` -> f (0), Pxy (1: complex64, the door's `_complex_array` :1328-1332). Lane w678: x and y of different
    shapes as SciPy 1.18.1's csd takes them (scipy/signal/_spectral_py.py :872-923): the axes other than `axis`
    broadcast (refused in SciPy's words when they cannot), the shorter signal is zero-padded along the axis to the
    longer's length n, which nperseg and its warning use; an empty x or y answers empty arrays of the broadcast shape
    with the shorter length along the axis (:882-885). Decided here once; nothing is copied (the program reads each
    input's own lines: signal/sig_body.mojo "csd of x and y of different shapes"). x and y of one shape take the
    words and work they took before. average='median' as welch's."""
    var fname = String("csd")
    var average = _average(q)
    var fs = f[unsafe_offset=_F_FS]
    var detrend = _detrend(q, fname)
    var onesided = q[unsafe_offset=_Q_ONESIDED] != 0
    var density = q[unsafe_offset=_Q_SCALING] == 1
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var other = _signal(a, q, _A_Y, _Q_Y, fname)
    var rx = len(sig.dims)
    var ry = len(other.dims)
    var same = rx == ry
    if same:
        for i in range(rx):  # small-loop(the shape words)
            if other.dims[i] != sig.dims[i]:
                same = False
    if rx != ry and q[unsafe_offset=_Q_AXIS] >= 0:
        # SciPy pops the same axis index from both shapes; with two ranks a nonnegative axis names different axes
        # of x and y (or none of the shorter one: an IndexError there)
        raise Error("ValueError: mojolearn.signal.csd: x and y of different ranks broadcast with the axis counted "
                    + "from the end (a negative axis), got axis=" + String(q[unsafe_offset=_Q_AXIS]))
    # the output's shape (np.broadcast_shapes of the axes other than `axis`, aligned from the end; the axis the
    # longer length)
    var rank = max(rx, ry)
    var ax_out = sig.axis + (rank - rx)
    var dims = List[Int](capacity=rank)
    for d in range(rank):  # small-loop(the output's axes)
        var ex = sig.dims[d - (rank - rx)] if d >= rank - rx else 1
        var ey = other.dims[d - (rank - ry)] if d >= rank - ry else 1
        if d == ax_out:
            dims.append(max(sig.n, other.n))
        elif ex == ey or ey == 1:
            dims.append(ex)
        elif ex == 1:
            dims.append(ey)
        else:
            raise Error("ValueError: x and y cannot be broadcast together.")
    if sig.outer * sig.n * sig.inner == 0 or other.outer * other.n * other.inner == 0:
        var empty = dims.copy()
        empty[ax_out] = min(sig.n, other.n)
        _ = _out(a, 0, empty.copy())
        _ = _out(a, 1, empty^)
        return
    var n = dims[ax_out]  # SciPy's n: the longer length (:891)
    var sp = _seg_params(a, q, f, n, 2, fname)
    var step = sp.nperseg - sp.noverlap
    var nseg = (n - sp.noverlap) // step
    if nseg <= 2:
        average = SIG_AVG_MEAN  # (as `_welch`)
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    sp.win.request[0].axis0 = frequency_axis(_out64(a, 0, keep), sp.nfft, keep, onesided, fs)
    var ydims = dims.copy()
    ydims[ax_out] = keep
    var y = _out(a, 1, ydims^)  # complex64 of the logical shape: the kernel's (re, im) words
    var job = _filter_job(SIG_OP_CSD, sig, y, keep, nseg)
    job.words[12] = Int64(sp.nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(sp.nfft)
    job.words[15] = Int64(detrend)
    job.words[17] = Int64(1 if onesided else 0)
    job.words[19] = Int64(average)
    if average == SIG_AVG_MEDIAN:
        job.words[20] = Int64(Int(bitcast[DType.uint32](_median_bias(nseg))))
    job.words[22] = Int64(other.address)
    var geo = List[Int64]()
    if not same:
        # the output's line geometry (the broadcast) and THE GEOMETRY TABLE of each input's own lines
        var outer = 1
        for d in range(ax_out):  # small-loop(the output's axes before the axis)
            outer *= dims[d]
        var inner = 1
        for d in range(ax_out + 1, rank):  # small-loop(the output's axes after the axis)
            inner *= dims[d]
        job.words[7] = Int64(outer)
        job.words[8] = Int64(inner)
        job.words[9] = Int64(n)
        job.words[21] = Int64(1)
        geo = _csd_geometry(sig, other, dims, ax_out)
        job.words[4] = Int64(Int(geo.unsafe_ptr()))
    if q[unsafe_offset=_Q_KEEP] != 0 and average != SIG_AVG_MEDIAN:
        job.words[6] = Int64(_kept_spectra(a, sig.outer * sig.inner + other.outer * other.inner, nseg, keep))
    _set_window(a, job, sp.win, 16, WS_DENSITY if density else WS_SPECTRUM, fs)
    _run(a, job)
    _ = len(geo)  # read by RUN
    _ = len(sp.win.request)


def _line_strides(s: _Sig, dims: List[Int], ax_out: Int) -> List[Int]:
    """lane w678: the stride of input `s`'s line index along each of the output's line axes (C order, the axis left
    out), 0 along an axis `s` is broadcast on (its extent 1 where the output's is not); `s`'s axes aligned from the
    end."""
    var rank = len(dims)
    var lead = rank - len(s.dims)
    var nd = rank - 1
    var st = List[Int](length=max(nd, 1), fill=0)
    var stride = 1
    var j = nd - 1
    for k in range(rank):  # small-loop(the output's axes, last first)
        var d = rank - 1 - k
        if d == ax_out:
            continue
        var e = s.dims[d - lead] if d >= lead else 1
        if e == 1 and dims[d] != 1:
            st[j] = 0
        else:
            st[j] = stride
        stride *= e
        j -= 1
    return st^


def _csd_geometry(sig: _Sig, other: _Sig, dims: List[Int], ax_out: Int) -> List[Int64]:
    """lane w678: THE GEOMETRY TABLE of csd's different-shape form (signal/sig_body.mojo): x's n, inner and lines,
    y's, the output's line-axis count and extents, then x's and y's line strides (`_line_strides`)."""
    var rank = len(dims)
    var nd = rank - 1
    var g = List[Int64](capacity=7 + 3 * nd)
    g.append(Int64(sig.n))
    g.append(Int64(sig.inner))
    g.append(Int64(sig.outer * sig.inner))
    g.append(Int64(other.n))
    g.append(Int64(other.inner))
    g.append(Int64(other.outer * other.inner))
    g.append(Int64(nd))
    for d in range(rank):  # small-loop(the output's line axes)
        if d != ax_out:
            g.append(Int64(dims[d]))
    var sx = _line_strides(sig, dims, ax_out)
    var sy = _line_strides(other, dims, ax_out)
    for j in range(nd):  # small-loop(x's strides)
        g.append(Int64(sx[j]))
    for j in range(nd):  # small-loop(y's strides)
        g.append(Int64(sy[j]))
    return g^


def _coherence(aa: FnIntPtr, qq: FnIntPtr, f: FnF64Ptr) raises:
    """scipy.signal.coherence (lane w752b): |Pxy|^2 / (Pxx Pyy) of csd and the two welch estimates, one-sided densities
    averaged by their mean, each the function of its name on its own request. The quotient is a cell of
    signal/more_cells.mojo on this column."""
    var q_own = List[Int](length=SIGNAL_FN_INTS, fill=0)
    for i in range(SIGNAL_FN_INTS):  # small-loop(the request's words)
        q_own[i] = qq[unsafe_offset=i]
    q_own[_Q_ONESIDED] = 1
    q_own[_Q_SCALING] = 1
    q_own[_Q_AVERAGE] = 0
    var parts = List[FnResult](capacity=3)
    var keeps = List[Int]()
    # lane w890: a call lent an array on the device keeps the three estimates there (`stay`), read by the quotient's launch
    var lent = aa[unsafe_offset=_A_LENT] != 0
    var stay = List[LentAnswers](capacity=3)
    var whole = lent
    var places = aa[unsafe_offset=_A_PLACES]
    for which in range(3):  # small-loop(the three estimates: of x, of y, of both)
        parts.append(_fields(_OP_CSD if which == 2 else _OP_WELCH))
        stay.append(LentAnswers(lent))
        var own = List[Int](length=SIGNAL_FN_ADDRESSES, fill=0)
        for i in range(SIGNAL_FN_ADDRESSES):  # small-loop(the request's addresses)
            own[i] = aa[unsafe_offset=i]
        var words = q_own.copy()
        if which == 1:
            # y in x's place
            own[_A_X] = aa[unsafe_offset=_A_Y]
            for i in range(9):  # small-loop(a shape's words)
                words[_Q_X + i] = qq[unsafe_offset=_Q_Y + i]
        own[_A_ALLOC] = Int(MutPointer(to=parts[which]))
        if lent:
            own[_A_LENT] = Int(MutPointer(to=stay[which]))
            if which < 2:
                var there = (places & (SIG_ON_X if which == 0 else SIG_ON_SECOND)) != 0
                own[_A_PLACES] = SIG_ON_ANSWER | (SIG_ON_X if there else 0)
        var a = FnIntPtr(unsafe_from_address=Int(own.unsafe_ptr()))
        var q = FnIntPtr(unsafe_from_address=Int(words.unsafe_ptr()))
        if which == 2:
            _csd(a, q, f)
        else:
            _welch(a, q, f)
        _ = len(own)  # read through their addresses above
        _ = len(words)
        if len(stay[which].made) == 2:
            keeps.append(stay[which].kept[0].shape[0])
        else:
            whole = False  # (host arrays, or an empty signal, whose empty answers are host fields)
            keeps.append(parts[which].fields[0].rows)
    var rx = qq[unsafe_offset=_Q_X]
    var ry = qq[unsafe_offset=_Q_Y]
    var keep = keeps[2]
    if keeps[0] != keep or keeps[1] != keep:
        raise Error("ValueError: operands could not be broadcast together: mojolearn.signal.coherence takes x and y "
                    + "whose estimates have the same frequencies")
    var dims = List[Int]()
    var steps = List[Int]()
    var strides: List[Int] = [1, 1]
    var axis = _axis(qq[unsafe_offset=_Q_AXIS], rx) + max(ry - rx, 0)
    for d in range(max(rx, ry) - 1, -1, -1):  # small-loop(the axes, the last first)
        var dx = d - max(ry - rx, 0)
        var dy = d - max(rx - ry, 0)
        var nx = qq[unsafe_offset=_Q_X + 1 + dx] if dx >= 0 else 1
        var ny = qq[unsafe_offset=_Q_Y + 1 + dy] if dy >= 0 else 1
        if d == axis:
            nx = keep
            ny = keep
        dims.insert(0, max(nx, ny))
        steps.insert(0, 0 if ny == 1 else strides[1])
        steps.insert(0, 0 if nx == 1 else strides[0])
        strides[0] *= nx
        strides[1] *= ny
    var total = 1
    for d in range(len(dims)):  # small-loop(the axes)
        total *= dims[d]
    var tables: List[Int64] = [Int64(len(dims)), Int64(strides[0])]
    for d in range(len(dims)):  # small-loop(the axes)
        tables.append(Int64(dims[d]))
    for d in range(2 * len(dims)):  # small-loop(the axes' two steps)
        tables.append(Int64(steps[d]))
    if whole and total > 0:
        var ctx = sequence_ctx()
        device_words_copy(ctx, _out(aa, 0, [keep]), stay[2].made[0].address, keep, FN_F64)
        # the auto spectra one after the other
        var both = _lent_fields(aa)[].room(strides[0] + strides[1])
        device_words_copy(ctx, both, stay[0].made[1].address, strides[0])
        device_words_copy(ctx, both + 4 * strides[0], stay[1].made[1].address, strides[1])
        var none = List[UInt64]()
        var t = SampleTables(none.copy(), none.copy(), none.copy(), tables^)
        t.lend_a(stay[2].made[1].address, 2 * total, FN_F32)
        t.lend_b(both, strides[0] + strides[1], FN_F32)
        t.there = True
        samples_run[MC_COHERENCE, DType.uint32, 1, not MEMBER_ROUTE_COLUMN_HOST](t, total, 60, _out(aa, 1, dims^))
        _ = len(stay)  # the estimates' words, read by the launches above
        return
    if lent and not whole and len(stay[0].made) + len(stay[1].made) + len(stay[2].made) > 0:
        raise Error("ValueError: operands could not be broadcast together: mojolearn.signal.coherence takes x and y "
                    + "whose estimates have the same frequencies")
    var freq = _out_here(aa, 0, [keep])
    if total == 0:
        _ = _out_here(aa, 1, dims^)
        return
    unsafe_memcpy(dest=_F64P(unsafe_from_address=freq),
                  src=_F64P(unsafe_from_address=Int(parts[2].fields[0].data.unsafe_ptr())), count=keep)
    # the auto spectra one after the other
    var auto = samples_words[DType.float32](Int(parts[0].fields[1].data.unsafe_ptr()), strides[0])
    var second = samples_words[DType.float32](Int(parts[1].fields[1].data.unsafe_ptr()), strides[1])
    auto.extend(second^)
    var cross = samples_words[DType.float32](Int(parts[2].fields[1].data.unsafe_ptr()), 2 * total)
    _ = len(parts)  # read through their addresses above
    var t = SampleTables(cross^, auto^, List[UInt64](), tables^)
    samples_run[MC_COHERENCE, DType.uint32, 1, not MEMBER_ROUTE_COLUMN_HOST](t, total, 60, _out_here(aa, 1, dims^))


def _istft(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_istft` -> t (field 0, float64), x (1, float32). Zxx is complex64 (a complex128 one cast once by the core),
    as the door admits it (`_admit_input(.., _WANT_COMPLEX_ONLY, False, ..)`, bindings/x_fft_door.mojo:197-234):
    rank and emptiness refused first, then a real array in that function's words."""
    var fname = String("istft")
    var fs = f[unsafe_offset=_F_FS]
    # lane w671 (T6): input_onesided=False is served as SciPy serves it (scipy/signal/_spectral_py.py istft
    # :1816-1820, :1871, :1910): nperseg defaults to the frequency count, the inverse is the complex ifft and the
    # signal comes back complex (complex64 here); it was refused
    var onesided = q[unsafe_offset=_Q_ONESIDED] != 0
    var boundary = q[unsafe_offset=_Q_BOUNDARY] != 0
    var psd = q[unsafe_offset=_Q_SCALING] == 1
    var zx = fn_array(a, q, _A_X, _Q_X, _Q_ZXX_DTYPE)
    _ = on_device_array(zx)  # lane w890: lent on the device (`_places`); its dtype the plain one
    if zx.rank() < 1:
        raise Error("ValueError: mojolearn.fft.istft: a must have at least one axis")
    for i in range(zx.rank()):  # small-loop(the array's axes)
        if zx.dims[i] < 1:
            raise Error("ValueError: mojolearn.fft.istft: a has no elements, shape " + fn_shape_text(zx.dims))
    if zx.dtype != FN_C64:
        raise Error("TypeError: mojolearn.fft.istft: a is real ('<f4'); this transform takes complex coefficients "
                    + "(complex64), or float32 (re, im) pairs with pairs=True")
    var rank = zx.rank()
    if rank < 2:
        raise Error("ValueError: Input stft must be at least 2d!")
    var ta = q[unsafe_offset=_Q_TIME_AXIS]
    var fa = q[unsafe_offset=_Q_FREQ_AXIS]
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
    var lens = sig_istft_lengths(nfreq, has_nperseg, q[unsafe_offset=_Q_N] if has_nperseg else 0, has_nfft,
                                 q[unsafe_offset=_Q_NFFT] if has_nfft else 0, has_noverlap, q[unsafe_offset=_Q_NOVERLAP] if has_noverlap else 0,
                                 onesided)
    var nperseg = lens.nperseg
    var nfft = lens.nfft
    var step = nperseg - lens.noverlap
    var w = _window(a, q, f, fname)
    var spec = w.spec
    if w.kind == 2:
        if len(w.values) != nperseg:
            raise Error("ValueError: window must have length of nperseg")
    else:
        spec = _window_spec_only(w, fname)
    var win = _seg_window(w, spec, nperseg)
    var crop = nperseg // 2 if boundary else 0
    var n_out = sig_istft_n_out(nperseg, nseg, step, crop)
    var shape = lead.copy()
    shape.append(n_out)
    var tlen = shape[0]
    win.request[0].axis0 = segment_axis(_out64(a, 0, tlen), tlen, Float64(0), 1, Float64(0), fs)
    if not onesided:
        _fields_at(a)[].dtypes[1] = FN_C64  # the schema's "entry" dtype: float32, complex64 for a two-sided input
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
    job.words[20] = Int64(crop)
    job.words[21] = Int64(0 if onesided else 1)
    _set_window(a, job, win, 22, WS_ISTFT_PSD if psd else WS_ISTFT_SPECTRUM, fs)
    _run(a, job)
    if win.request[0].nola != 0:  # (the request, read and written by RUN)
        # SciPy's UserWarning (scipy/signal/_spectral_py.py istft :1902-1907), its words, once per call (category 1)
        _fields_at(a)[].notice(1, String("NOLA condition failed, STFT may not be invertible.")
                               + (String("") if boundary else String(" Possibly due to missing boundary")))


# ---------------------------------------------------------------- wavelets (PyWavelets' names)


def _wavelet_order(a: FnIntPtr, q: FnIntPtr, fname: String) raises -> Int:
    """The code of the wavelet's TEXT (`wavelet_order`)."""
    var name = fn_text(a[unsafe_offset=_A_WAVELET], q[unsafe_offset=_Q_WAVELET])
    var order = wavelet_order(name)
    if order == -1:
        raise Error("ValueError: Unknown wavelet name '" + name + "', check wavelist() for the list of available "
                    + "builtin wavelets.")
    if order == 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": the wavelet '" + name + "' is not available (its "
                    + "filter is a table that no formula gives); use sym20 or coif17 for a smooth, nearly symmetric one")
    return order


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
    var mode = q[unsafe_offset=_Q_EXT]  # SIG_EXT_*
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var flen = len(f.dec_lo)
    var job = _wave_job(f, True)
    var n_out = dwt_length(sig.n, flen, mode)
    var ca = _out(a, 0, sig.with_axis(n_out))
    var cd = _out(a, 1, sig.with_axis(n_out))
    var at = _program(job, SIG_OP_DWT, sig.address, ca, sig.outer, sig.inner, sig.n, n_out, flen)
    job.words[at + 6] = Int64(cd)
    job.words[at + 12] = Int64(mode)
    _run(a, job)


def _wavedec(a: FnIntPtr, q: FnIntPtr) raises:
    """`_wavedec` (bindings/signal_door.mojo:1556-1592): one dwt program per level, each reading the previous level's
    cA. Python's list [cA_n, cD_n, ..., cD_1] is the RESULT's fields "coeffs_0" .. "coeffs_<level>" in that order,
    each of data's shape with its own length along the axis (audit P3-F4: the lane returned one flat block plus a
    lengths vector, a stand-in waverec read back only with two more C-only values). The intermediate cA's are held
    here; every list array is written in place in its field."""
    var fname = String("wavedec")
    var f = WaveletFilters(_wavelet_order(a, q, fname))
    var flen = len(f.dec_lo)
    var mode = q[unsafe_offset=_Q_EXT]
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var level = dwt_max_level(sig.n, flen)
    if fn_given(q, _Q_LEVEL_GIVEN):  # level's absent-value flag (int 74)
        level = q[unsafe_offset=_Q_LEVEL]
        if level < 0:
            raise Error("ValueError: Level value of " + String(level) + " is too low . Minimum level is 0.")
    # the lengths along the axis, level by level
    var ns = List[Int]()
    ns.append(sig.n)
    for _ in range(level):  # driver-loop: over the levels (lengths only)
        ns.append(dwt_length(ns[len(ns) - 1], flen, mode))
    # the fields in Python's list order: coeffs_0 = cA_n, coeffs_j = cD_(level + 1 - j)
    var ca_n = _out_named(a, String("coeffs_0"), FN_F32, sig.with_axis(ns[level]))
    if level == 0:
        var count = sig.outer * sig.n * sig.inner
        if a[unsafe_offset=_A_LENT] != 0:
            device_words_copy(sequence_ctx(), ca_n, sig.address, count)
            return
        # the list is [data]: the signal's float32 words, copied once (one memcpy; no program runs)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=ca_n), src=_F32P(unsafe_from_address=sig.address), count=count)
        return
    var detail_at = List[Int](length=level + 1, fill=0)  # cD_k's field address
    for j in range(1, level + 1):  # small-loop(the details, coarsest first: the list's order)
        var k = level + 1 - j
        detail_at[k] = _out_named(a, "coeffs_" + String(j), FN_F32, sig.with_axis(ns[k]))
    var per_line = sig.outer * sig.inner
    var job = _wave_job(f, True)
    var x = sig.address
    for k in range(1, level + 1):  # driver-loop: over the levels (one dwt program each)
        var n_out = ns[k]
        var ca: Int
        if k == level:
            ca = ca_n
        elif a[unsafe_offset=_A_LENT] != 0:
            ca = _lent_fields(a)[].room(per_line * n_out)  # lane w890: the next level reads it on the device
        else:
            job.held.append(List[Float32](unsafe_uninit_length=max(per_line * n_out, 1)))
            ca = Int(job.held[len(job.held) - 1].unsafe_ptr())
        var cd = detail_at[k]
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


def _recon_mode(q: FnIntPtr) -> Int:
    """The mode word of a reconstruction's programs: periodization has its own, every other mode the plain filter bank
    (0). Once per call."""
    return SIG_EXT_PERIODIZATION if q[unsafe_offset=_Q_EXT] == SIG_EXT_PERIODIZATION else 0


def _idwt(a: FnIntPtr, q: FnIntPtr) raises:
    """`_idwt`: either coefficient may be absent (zeros of the other's shape; SHARED NEED X6 lets a C caller omit
    one: GEN marks an array optional only when Python's default is None)."""
    var fname = String("idwt")
    var f = WaveletFilters(_wavelet_order(a, q, fname))
    var mode = _recon_mode(q)
    var has_a = a[unsafe_offset=_A_X] != 0
    var has_d = a[unsafe_offset=_A_Y] != 0
    if not has_a and not has_d:
        raise Error("ValueError: At least one coefficient parameter must be specified.")
    var job = _wave_job(f, False)
    # a raising call stays out of a conditional expression (AGENTS.md part 6)
    var one_slot = _A_X if has_a else _A_Y
    var one_shape = _Q_X if has_a else _Q_Y
    var one = _signal(a, q, one_slot, one_shape, fname)
    var other_addr: Int
    var zeros_there = 0  # lane w890: which of the two is the zeros made on the device
    if not has_a or not has_d:
        var count = one.outer * one.n * one.inner
        if a[unsafe_offset=_A_LENT] != 0:
            other_addr = _lent_fields(a)[].room(count, True)
            zeros_there = SIG_ON_STATE if has_a else SIG_ON_X
        else:
            job.held.append(List[Float32](length=max(count, 1), fill=Float32(0)))
            other_addr = Int(job.held[len(job.held) - 1].unsafe_ptr())
    else:
        var two = _signal(a, q, _A_Y, _Q_Y, fname)
        if len(two.dims) != len(one.dims) or not _same_but_axis(one.dims, two.dims, -1) or two.n != one.n:
            raise Error("ValueError: Mismatch in shape of approximation and detail coefficients.")
        other_addr = two.address
    var a_addr = one.address if has_a else other_addr
    var d_addr = other_addr if has_a else one.address
    var flen = len(f.rec_lo)
    var full = idwt_length(one.n, flen, mode)
    if full < 1:
        raise Error("ValueError: mojolearn.signal.idwt: the coefficients are shorter than the filter")
    var y = _out(a, 0, one.with_axis(full))
    var at = _program(job, SIG_OP_IDWT, a_addr, y, one.outer, one.inner, one.n, full, flen)
    job.words[at] = job.words[at] | Int64(zeros_there)
    job.words[at + 5] = Int64(d_addr)
    job.words[at + 12] = Int64(mode)
    job.words[at + 13] = Int64(one.n)
    _run(a, job)


def _waverec(a: FnIntPtr, q: FnIntPtr) raises:
    """`_waverec` (bindings/signal_door.mojo:1660-1698) over Python's list of coefficient arrays as the ARRAY LIST
    "coeffs" (audit-p3-f3a L1: the table at address 0, word 0 the count, per item address / cols / dtype / the
    address of its 9-word shape block; each item of any rank and numeric dtype, admitted to float32 as the door's
    `_coef_in` does, in list order): idwt from the coarsest level up (one program each); a cA one longer than its cD
    is read without its last word, as pywt crops it. One coefficient: the result is that array (float32). Audit
    P3-F4: the lane took one flat block plus `coeff_lengths` / `coeff_shape`, values Python does not have, and
    checked only the total length; wavedec's fields given back in order now round-trip."""
    var fname = String("waverec")
    var table = a[unsafe_offset=_A_X]
    var count = Int(_I64P(unsafe_from_address=table)[unsafe_offset=0]) if table != 0 else 0
    if count < 1:
        raise Error("ValueError: Coefficient list too short (minimum 1 arrays required).")
    var f = WaveletFilters(_wavelet_order(a, q, fname))
    var flen = len(f.rec_lo)
    var mode = _recon_mode(q)
    var first = _list_item(table, 0, fname)
    # lane w890: which of a program's two arrays are on the device: a caller's lent one, or the level before's answer
    var a_there = on_device_array(first)
    var axis = _axis(q[unsafe_offset=_Q_AXIS], first.rank())
    var a0 = fn_as_f32(first)
    if count == 1:
        # one coefficient: the result is that array as float32, copied once (one memcpy)
        var dst = _out(a, 0, first.dims.copy())
        if a_there:
            device_words_copy(sequence_ctx(), dst, a0.address, first.count())
            return
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=a0.address),
                      count=first.count())
        _ = len(a0.held)
        return
    var held_in = List[List[Float32]]()  # the items' float32 casts, alive across RUN (empty when borrowed)
    var a_addr = a0.address
    var a_len = first.dims[axis]
    var a_dims = first.dims.copy()
    var kept = List[Float32]()
    swap(kept, a0.held)  # the cast's words move with their heap block: the address stays
    held_in.append(kept^)
    var job = _wave_job(f, False)
    for i in range(1, count):  # driver-loop: over the levels, coarsest first
        var d = _list_item(table, i, fname)
        var d_there = on_device_array(d)
        var d_axis = _axis(q[unsafe_offset=_Q_AXIS], d.rank())
        var d_len = d.dims[d_axis]
        if not _same_but_axis(a_dims, d.dims, d_axis) or (a_len != d_len and a_len != d_len + 1):
            raise Error("ValueError: coefficient shape mismatch")
        var df = fn_as_f32(d)
        var outer = 1
        for k in range(d_axis):  # small-loop(the axes before)
            outer *= d.dims[k]
        var inner = 1
        for k in range(d_axis + 1, d.rank()):  # small-loop(the axes after)
            inner *= d.dims[k]
        var full = idwt_length(d_len, flen, mode)
        var y: Int
        if i == count - 1:
            var shape = d.dims.copy()
            shape[d_axis] = full
            y = _out(a, 0, shape^)
        elif a[unsafe_offset=_A_LENT] != 0:
            y = _lent_fields(a)[].room(outer * full * inner)
        else:
            job.held.append(List[Float32](unsafe_uninit_length=max(outer * full * inner, 1)))
            y = Int(job.held[len(job.held) - 1].unsafe_ptr())
        var at = _program(job, SIG_OP_IDWT, a_addr, y, outer, inner, d_len, full, flen)
        job.words[at] = job.words[at] | Int64((SIG_ON_X if a_there else 0) | (SIG_ON_STATE if d_there else 0))
        a_there = a[unsafe_offset=_A_LENT] != 0
        job.words[at + 5] = Int64(df.address)
        job.words[at + 12] = Int64(mode)
        job.words[at + 13] = Int64(a_len)
        var dk = List[Float32]()
        swap(dk, df.held)
        held_in.append(dk^)
        a_addr = y
        a_len = full
        a_dims = d.dims.copy()
        a_dims[d_axis] = full
    _run(a, job)
    _ = len(held_in)


def _list_item(table: Int, i: Int, fname: String) raises -> FnArray:
    """Item `i` of an ARRAY LIST table (module note): its address, MOJOLEARN dtype and shape (from its shape block),
    refused as the door's `_signal` refuses an array of no axis."""
    var t = _I64P(unsafe_from_address=table)
    var at = 1 + _LIST_WORDS * i
    var block = Int(t[unsafe_offset=at + 3])
    var dims = List[Int]()
    if block != 0:
        var s = _I64P(unsafe_from_address=block)
        var rank = Int(s[unsafe_offset=0])
        if rank < 0 or rank > 8:
            raise Error("RuntimeError: mojolearn core: an ARRAY LIST item of rank " + String(rank))
        for k in range(rank):  # small-loop(the item's axes: at most 8)
            dims.append(Int(s[unsafe_offset=1 + k]))
    if len(dims) < 1:
        raise Error("ValueError: mojolearn.signal." + fname + ": x must have at least one axis")
    return FnArray(Int(t[unsafe_offset=at]), Int(t[unsafe_offset=at + 2]), dims^)


def _cwt(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_cwt` -> coefs (sized 0, float32 (len(scales),) + data.shape), frequencies (1, float64). method 'conv' (the
    schema refuses the others in the door's words)."""
    var fname = String("cwt")
    var name = fn_text(a[unsafe_offset=_A_WAVELET], q[unsafe_offset=_Q_WAVELET])
    var kind = cwt_kind(name)
    if kind == 0:
        raise Error("ValueError: mojolearn.signal.cwt: the wavelet '" + name + "' is not available; the continuous "
                    + "wavelets are morl and mexh")
    var period = f[unsafe_offset=_F_PERIOD]
    var precision = q[unsafe_offset=_Q_PRECISION]
    if precision < 1 or precision > CWT_MAX_PRECISION:
        raise Error("ValueError: mojolearn.signal.cwt: precision must be between 1 and " + String(CWT_MAX_PRECISION)
                    + " (the wavelet on 2**precision points), got " + String(precision))
    var scales = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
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
    var plan = sig_cwt_plan(tables, wavelet_central(tables.psi), scales, period)
    var coefs = _out(a, 0, shape^)
    _write64(AskWords(unsafe_from_address=_out_here(a, 1, [len(scales)])), plan.freqs)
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
        job.words[at + 2] = Int64(coefs + 4 * per * si)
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
    var target = Float32(f[unsafe_offset=_F_TARGET])
    var k = Float32(f[unsafe_offset=_F_K])
    var sig = _signal(a, q, _A_X, _Q_X, fname)
    var pos = _out(a, 0, sig.dims.copy())
    var neg = _out(a, 1, sig.dims.copy())
    var job = _filter_job(SIG_OP_CUSUM, sig, pos, sig.n, 1)
    job.words[6] = Int64(neg)
    job.words[18] = Int64(Int(bitcast[DType.uint32](target)))
    job.words[19] = Int64(Int(bitcast[DType.uint32](k)))
    _run(a, job)


def _bocpd(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """`_bocpd` -> R (sized 0, float64 (n + 1, n + 1)), maxes (1, int64 (n + 1,)). The data are float64, or float32
    widened exactly here (where they lie, when they were lent on the device), (n,) or (n, 1)."""
    var fname = String("online_changepoint_detection")
    var lam = f[unsafe_offset=_F_LAM]
    var alpha = f[unsafe_offset=_F_ALPHA]
    var beta = f[unsafe_offset=_F_BETA]
    var kappa = f[unsafe_offset=_F_KAPPA]
    var mu = f[unsafe_offset=_F_MU]
    if not (lam >= Float64(1)) or not (alpha > Float64(0)) or not (beta > Float64(0)) or not (kappa > Float64(0)):
        raise Error("ValueError: mojolearn.signal.online_changepoint_detection: lam must be at least 1 and alpha, "
                    + "beta, kappa positive")
    var x = fn_array(a, q, _A_X, _Q_X, _Q_DT1)
    var there = on_device_array(x)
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
    var address = x.address
    var held = List[UInt64]()
    var wide = List[DeviceBuffer[DType.uint64]]()
    if x.dtype == FN_F32 and n > 0:
        if there:
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                wide.append(wide_words(x.address, n, FN_F32))
                address = Int(wide[0].unsafe_ptr())
        else:
            held = samples_words[DType.float32](x.address, n)
            address = Int(held.unsafe_ptr())
    var job = _Job()
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(SIG_OP_BOCPD)
    job.words[1] = Int64(address)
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
    _ = len(held)  # read by RUN
    _ = wide^


# ---------------------------------------------------------------- lane w530-t15: detrend, convolve, correlate, the
# conversions zpk2tf / zpk2sos / sos2tf, and scipy.integrate's trapezoid / cumulative_trapezoid / simpson. Each a
# program of the column's table (signal/sig_plan.mojo DETREND, CONV, FFTCONV, INTEGRATE, DESIGN), the request read
# once here; nothing per element on the host.


def _heap_sort(mut v: List[Int]):
    """v ascending (a heap sort: O(k log k) over a parameter's list, no allocation)."""
    var n = len(v)
    var start = n // 2 - 1
    while start >= 0:  # driver-loop: heapify
        _sift(v, start, n)
        start -= 1
    var end = n - 1
    while end > 0:  # driver-loop: the sorted tail
        var t = v[0]
        v[0] = v[end]
        v[end] = t
        _sift(v, 0, end)
        end -= 1


def _sift(mut v: List[Int], root_in: Int, n: Int):
    var root = root_in
    while 2 * root + 1 < n:  # driver-loop: the sift down
        var child = 2 * root + 1
        if child + 1 < n and v[child] < v[child + 1]:
            child += 1
        if v[root] >= v[child]:
            return
        var t = v[root]
        v[root] = v[child]
        v[child] = t
        root = child


def _detrend_fn(a: FnIntPtr, q: FnIntPtr) raises:
    """`detrend` -> ret (field 0, float32, data's shape): the pieces from the breakpoints (type 'linear'; one piece
    for 'constant'), their centre / S and run tables, one DETREND program."""
    var fname = String("detrend")
    var linear = q[unsafe_offset=_Q_DETREND] == 12
    var x = fn_array(a, q, _A_X, _Q_X, -1)
    var axis = _axis(q[unsafe_offset=_Q_AXIS], x.rank())
    var sig = _Sig(x.address, x.dims.copy(), axis)
    var n = sig.n
    var bounds = List[Int]()
    bounds.append(0)
    bounds.append(n)
    if linear:
        var bp = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
        for i in range(len(bp)):  # small-loop(the breakpoints: a parameter's values)
            var v = bp[i]
            if not (v == v) or v > Float64(9.0e18) or v < Float64(-9.0e18) or Float64(Int(v)) != v:
                raise Error("TypeError: mojolearn.signal.detrend: breakpoints are integer indices into data, got "
                            + String(v))
            var b = Int(v)
            if b > n:
                raise Error("ValueError: Breakpoints must be less than length of data along given axis.")
            if b < 0:
                # SciPy refuses it too (scipy/signal/_signaltools.py detrend, SciPy 1.18): bp = sort(unique([0, bp,
                # N])) puts the part [b, 0) first, its slice data[b:0] is empty while A has -b rows, and
                # scipy.linalg.lstsq raises "Shape mismatch: a and b should have the same number of rows (-b != 0)".
                # Every negative breakpoint meets that part, so no negative breakpoint has a SciPy answer to follow.
                raise Error("ValueError: mojolearn.signal.detrend: breakpoints are indices from 0, got " + String(b)
                            + " (SciPy refuses a negative breakpoint too: the part before index 0 has no data)")
            bounds.append(b)
        _heap_sort(bounds)
    var starts = List[Int]()
    for i in range(len(bounds)):  # small-loop(the sorted breakpoints: numpy.unique)
        if i == 0 or bounds[i] != bounds[i - 1]:
            starts.append(bounds[i])
    var y = _out(a, 0, sig.dims.copy())
    if sig.outer * sig.inner * n == 0:
        return  # an empty array: SciPy returns it as it is
    var pieces = len(starts) - 1
    var tables = List[Int32](length=2 * (pieces + 1), fill=Int32(0))
    var cs = List[Float32](length=2 * pieces, fill=Float32(0))
    var runs = 0
    for p in range(pieces):  # small-loop(the pieces)
        var count = starts[p + 1] - starts[p]
        tables[p] = Int32(starts[p])
        tables[pieces + 1 + p] = Int32(runs)
        runs += (count + TREND_CHUNK - 1) // TREND_CHUNK
        cs[2 * p] = welch_centre(count)
        cs[2 * p + 1] = welch_sxx(count)
    tables[pieces] = Int32(n)
    tables[2 * pieces + 1] = Int32(runs)
    var job = _filter_job(SIG_OP_DETREND, sig, y, n, pieces)
    job.words[12] = Int64(SIG_DETREND_LINEAR if linear else SIG_DETREND_CONSTANT)
    job.words[13] = Int64(runs)
    _set_tables(job, cs^, List[Float32](), List[Float32]())
    job.words[4] = Int64(Int(tables.unsafe_ptr()))
    _run(a, job)
    _ = len(tables)  # read by RUN


def _fast_len(target: Int) -> Int:
    """The smallest 2^a 3^b 5^c >= target (scipy.fft.next_fast_len(target, real=True): the FFT family's native
    radices)."""
    var best = 1
    while best < target:  # driver-loop: the first power of two at or past the target
        best *= 2
    var p5 = 1
    while p5 < 2 * target:  # driver-loop: over the powers of five
        var p35 = p5
        while p35 < 2 * target:  # driver-loop: over the powers of three
            var v = p35
            while v < target:  # driver-loop: over the powers of two
                v *= 2
            if v < best:
                best = v
            p35 *= 3
        p5 *= 5
    return best


def _fft_faster(s1: List[Int], s2: List[Int], mode: Int) -> Bool:
    """scipy.signal's _fftconv_faster(x, h, mode) over the shapes (x = s1, h = s2; _conv_ops' operation counts and
    the tuned constants), in pinned float64 so every host decides the same way."""
    var r = len(s1)
    var p1 = 1
    var p2 = 1
    var po = 1
    var pf = 1
    for d in range(r):  # small-loop(the axes)
        p1 *= s1[d]
        p2 *= s2[d]
        var o = s1[d] + s2[d] - 1 if mode == 0 else (abs(s1[d] - s2[d]) + 1 if mode == 2 else s1[d])
        po *= o
        pf *= s1[d] + s2[d] - 1
    var direct: Float64
    if r == 1:
        var a1 = s1[0]
        var a2 = s2[0]
        if mode == 0:
            direct = Float64(a1 * a2)
        elif mode == 2:
            direct = Float64((a2 - a1 + 1) * a1) if a2 >= a1 else Float64((a1 - a2 + 1) * a2)
        else:
            direct = Float64(a1 * a2) if a1 < a2 else Float64(a1 * a2 - (a2 // 2) * ((a2 + 1) // 2))
    elif mode == 1:
        direct = Float64(p1 * p2)
    else:
        direct = Float64(min(p1, p2) * po)
    var nn = Float64(pf)
    var fft_ops = identical_mul64(identical_mul64(Float64(3), nn), identical_log64(nn))
    var c_fft: Float64
    var c_direct: Float64
    var offset = Float64(-1e-3) if r == 1 else Float64(-1e-4)
    if r == 1:
        if mode == 2:
            c_fft = 1.89095737e-9
            c_direct = 2.1364985e-10
        elif mode == 0:
            c_fft = 1.7649070e-9
            c_direct = 2.1414831e-10
        elif p2 <= p1:
            c_fft = 3.2646654e-9
            c_direct = 2.8478277e-10
        else:
            c_fft = 3.21635404e-9
            c_direct = 1.1773253e-8
            offset = -1e-5
    elif mode == 2:
        c_fft = 1.85927e-9
        c_direct = 2.11242e-8
    elif mode == 0:
        c_fft = 1.99817e-9
        c_direct = 1.66174e-8
    else:
        c_fft = 2.04735e-9
        c_direct = 1.55367e-8
    return identical_mul64(c_fft, fft_ops) < identical_mul64(c_direct, direct) + offset


struct _I64Words(Movable):
    """An integer or bool array's int64 words: the caller's own (int64) or a widened copy (`held`)."""
    var address: Int
    var held: List[Int64]

    def __init__(out self, address: Int, var held: List[Int64]):
        self.address = address
        self.held = held^


def _as_i64(x: FnArray) raises -> _I64Words:
    """lane w671: the int64 words of an int32, int64 or bool array (numpy's exact widening; a bool is 0 / 1), once
    per call: an int64 array as given, otherwise one conversion split across the host's cores
    (core/admitted_cast_elements.mojo)."""
    var n = x.count()
    if x.dtype == FN_I64:
        return _I64Words(x.address, List[Int64]())
    var held = List[Int64](length=max(n, 1), fill=Int64(0))
    var src = HP_I32 if x.dtype == FN_I32 else HP_U8  # a bool's bytes are 0 / 1
    if admitted_cast_elements(x.address, src, Int(held.unsafe_ptr()), HP_I64, n) != 0:
        raise Error("RuntimeError: mojolearn core: signal function entry: an integer input could not be widened")
    var address = Int(held.unsafe_ptr())
    return _I64Words(address, held^)


def _conv_fn(a: FnIntPtr, q: FnIntPtr, corr: Bool) raises:
    """`convolve` / `correlate` -> out (field 0: float32, or for two integer / bool inputs int64, int32 or bool, the
    exact sum: lane w671): the geometry of the mode, the method (SciPy's choice rule for 'auto'), one CONV or FFTCONV
    program."""
    var fname = String("correlate") if corr else String("convolve")
    var x1 = fn_array(a, q, _A_X, _Q_X, _Q_DT1)
    var x2 = fn_array(a, q, _A_Y, _Q_Y, _Q_DT2)
    # lane w890: an array lent on the device (`_places` told RUN) is float32: read as the caller's own words below
    _ = on_device_array(x1)
    _ = on_device_array(x2)
    var r = x1.rank()
    if r != x2.rank():
        raise Error("ValueError: in1 and in2 should have the same dimensionality" if corr
                    else "ValueError: volume and kernel should have the same dimensionality")
    var mode = q[unsafe_offset=_Q_CONV_MODE]
    var method = q[unsafe_offset=_Q_METHOD]
    for d in range(r):  # small-loop(the axes)
        if x1.dims[d] < 1 or x2.dims[d] < 1:
            raise Error("ValueError: mojolearn.signal." + fname + ": in1 and in2 must not be empty (shapes "
                        + fn_shape_text(x1.dims) + " and " + fn_shape_text(x2.dims) + ")")
    var swap = False
    if mode == 2 and r > 0:
        var ok1 = True
        var ok2 = True
        for d in range(r):  # small-loop(the axes)
            ok1 = ok1 and x1.dims[d] >= x2.dims[d]
            ok2 = ok2 and x2.dims[d] >= x1.dims[d]
        if not (ok1 or ok2):
            raise Error("ValueError: For 'valid' mode, one must be at least as large as the other in every dimension")
        swap = not ok1
    var int1 = fn_is_integer(x1.dtype)
    var int2 = fn_is_integer(x2.dtype)
    var bool1 = x1.dtype == MEMBER_BOOL
    var bool2 = x2.dtype == MEMBER_BOOL
    # lane w671 (T6): two integer or bool inputs are summed EXACTLY in int64 (signal/sig_body.mojo "INTEGERS"; an
    # integer sum is order-free, so identity needs no float32) and answered in the reference's dtype, numpy's
    # result_type of the two (scipy.signal.convolve / correlate direct, scipy/signal/_signaltools.py:259-308,
    # :1530-1539): bool for two bools (True where the sum is nonzero), int64 when either is int64, else int32 (its sum
    # wrapped modulo 2**32, as numpy's). Every method gives this answer: SciPy's own FFT rounds back to the same
    # integers while they stay within float64's exact range, and SciPy chooses 'direct' past it. Before, they were
    # summed in float32 (rounded above 2**24) and answered float32.
    # TWO INTEGER INPUTS BY TRANSFORM (lane w705b): the float32 FFT rounds back to the exact integer only for inputs so
    # small that the direct sum costs as little (audit w671a: its error is of order 2**-24 log2(L) ||in1|| ||in2||), so
    # it never serves them. The transform that does is an integer one (signal/ntt_body.mojo: modulo primes, every step
    # exact), O(L log L) for a full result of up to 2**26 words, and it answers the direct sum's own integers. method
    # 'fft' asks for it; 'auto' takes it where its operation count is below the direct sum's (`ntt_pays`); 'direct'
    # never does.
    var integers = (int1 or bool1) and (int2 or bool2)
    var out_kind = CONV_OUT_F32
    var out_dtype = FN_F32
    if integers:
        if bool1 and bool2:
            out_kind = CONV_OUT_BOOL
            out_dtype = MEMBER_BOOL
        elif x1.dtype == FN_I64 or x2.dtype == FN_I64:
            out_kind = CONV_OUT_I64
            out_dtype = FN_I64
        else:
            out_kind = CONV_OUT_I32
            out_dtype = FN_I32
    var use_fft = method == 2 and not integers
    if method == 0 and r > 0 and not (int1 or int2 or integers):
        # scipy.signal.choose_conv_method (SciPy 1.18), and the one place we differ from it, with the reason: a float
        # with an integer input goes 'direct' here, where SciPy goes 'direct' only when max|in1| max|in2| min(size)
        # > 2**52 - 1 (its float64 FFT's exact range) and otherwise uses the operation-count rule: our FFT runs in
        # float32, so the same test against OUR precision would be met by almost every integer input and would need a
        # pass over both arrays' values before the choice. Two integer / bool inputs take the exact integer sum above.
        # Otherwise (floats, a float with a bool) the operation-count rule, as SciPy.
        use_fft = _fft_faster(x2.dims, x1.dims, mode) if swap else _fft_faster(x1.dims, x2.dims, mode)
    if r == 0:
        use_fft = False  # two scalars: SciPy returns their product
    var g = List[Int64](length=1 + 5 * r, fill=Int64(0))
    g[0] = Int64(r)
    var out_dims = List[Int]()
    var fft_words = 1
    for d in range(r):  # small-loop(the axes)
        var s1 = x1.dims[d]
        var s2 = x2.dims[d]
        var od: Int
        var start: Int
        if mode == 0:
            od = s1 + s2 - 1
            start = 0
        elif mode == 1:
            od = s1
            start = (s2 - 1) // 2
        else:
            od = abs(s1 - s2) + 1
            start = min(s1, s2) - 1
        var fd = _fast_len(s1 + s2 - 1)
        fft_words *= fd
        g[1 + d] = Int64(s1)
        g[1 + r + d] = Int64(s2)
        g[1 + 2 * r + d] = Int64(od)
        g[1 + 3 * r + d] = Int64(start)
        g[1 + 4 * r + d] = Int64(fd)
        out_dims.append(od)
    if use_fft and 2 * fft_words > 2147483647:
        raise Error("ValueError: mojolearn.signal." + fname + ": method='fft' needs more than 2**31 - 1 words; use "
                    + "method='direct'")
    _fields_at(a)[].dtypes[0] = out_dtype  # the schema's "entry" dtype: float32, or the integers' (lane w671)
    var y = _out(a, 0, out_dims.copy())
    var total = 1
    for d in range(r):  # small-loop(the axes)
        total *= out_dims[d]
    var job = _Job()
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(SIG_OP_FFTCONV if use_fft else SIG_OP_CONV)
    job.words[2] = Int64(y)
    job.words[3] = Int64(Int(g.unsafe_ptr()))
    job.words[7] = Int64(1)
    job.words[8] = Int64(1)
    job.words[9] = Int64(x1.count())
    job.words[10] = Int64(total)
    job.words[11] = Int64(r)
    job.words[12] = Int64(1 if corr else 0)
    job.words[13] = Int64(x2.count())
    job.words[15] = Int64(out_kind)
    if integers and r > 0 and method != 1:
        var gp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(g.unsafe_ptr()))
        var log_len = ntt_length_log(gp)
        if log_len >= 0 and (method == 2 or ntt_pays(gp, log_len, out_kind)):
            job.words[14] = Int64(1)
    if integers:
        # the int64 words of each input: an int64 array as given, an int32 / bool one widened once (in parallel)
        var w1 = _as_i64(x1)
        var w2 = _as_i64(x2)
        job.words[1] = Int64(w1.address)
        job.words[22] = Int64(w2.address)
        _run(a, job)
        _ = len(w1.held)
        _ = len(w2.held)
    else:
        var a1 = fn_as_f32(x1)
        var a2 = fn_as_f32(x2)
        job.words[1] = Int64(a1.address)
        job.words[22] = Int64(a2.address)
        _run(a, job)
        _ = len(a1.held)
        _ = len(a2.held)
    _ = len(g)  # read by RUN
    if use_fft:
        # SciPy's RuntimeWarning when the first output word is NaN or infinite (its exponent bits all ones)
        var v0 = _first_word(a, y)
        if (bitcast[DType.uint32](v0) & UInt32(0x7F800000)) == UInt32(0x7F800000):
            _fields_at(a)[].notice(2, String("Use of fft convolution on input with NAN or inf results in NAN or inf "
                                             + "output. Consider using method='direct' instead."))


def _roots_in(x: FnArray, what: String, fname: String) raises -> List[Float64]:
    """A root list (complex128 taken as given, or real: int / float) as (re, im) float64 words; a scalar is one root."""
    var n = x.count()
    var out = List[Float64](capacity=2 * max(n, 1))
    if x.address == 0 or n == 0:
        return out^
    for i in range(n):  # small-loop(the roots: a filter's few dozen)
        var re = Float64(0)
        var im = Float64(0)
        if x.dtype == FN_C128:
            re = _F64P(unsafe_from_address=x.address)[unsafe_offset=2 * i]
            im = _F64P(unsafe_from_address=x.address)[unsafe_offset=2 * i + 1]
        elif x.dtype == FN_F64:
            re = _F64P(unsafe_from_address=x.address)[unsafe_offset=i]
        elif x.dtype == FN_F32:
            re = Float64(_F32P(unsafe_from_address=x.address)[unsafe_offset=i])
        elif x.dtype == FN_I64:
            re = Float64(_I64P(unsafe_from_address=x.address)[unsafe_offset=i])
        elif x.dtype == FN_I32:
            re = Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=x.address)[unsafe_offset=i])
        else:
            raise Error("TypeError: mojolearn.signal." + fname + ": " + what + " must be numbers (complex, float or "
                        + "int), got dtype code " + String(x.dtype))
        out.append(re)
        out.append(im)
    return out^


def _zpk2tf_fn(a: FnIntPtr, q: FnIntPtr) raises:
    """`zpk2tf` -> b (field 0), a (1): float64, or complex128 where the roots do not come in conjugate pairs (numpy.poly's
    rule); z 1-D (b (len(z) + 1,)) or 2-D (one numerator per row, b (rows, len(z[0]) + 1))."""
    var fname = String("zpk2tf")
    var zx = fn_array(a, q, _A_X, _Q_X, _Q_DT1)
    var px = fn_array(a, q, _A_Y, _Q_Y, _Q_DT2)
    if zx.rank() > 2 or px.rank() > 1:
        raise Error("ValueError: mojolearn.signal.zpk2tf: z is 1-D (or 2-D: one set of zeros per row) and p 1-D, got "
                    + fn_shape_text(zx.dims) + " and " + fn_shape_text(px.dims))
    var rows = zx.dims[0] if zx.rank() == 2 else 1
    var nz = zx.dims[1] if zx.rank() == 2 else zx.count()
    var np = px.count()
    var k = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
    if len(k) == 0:
        raise Error("TypeError: mojolearn.signal.zpk2tf: k is required (a number, or one per row of z)")
    if len(k) != 1 and (zx.rank() != 2 or len(k) != rows):
        raise Error("ValueError: mojolearn.signal.zpk2tf: k has " + String(len(k)) + " values; give one, or one per "
                    + "row of a 2-D z")
    var count = (rows + 1) + 2 * rows * (nz + 1) + 2 * (np + 1)
    var b_shape = List[Int]()
    if zx.rank() == 2:
        b_shape.append(rows)
    b_shape.append(nz + 1)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if a[unsafe_offset=_A_PLACES] != 0:  # lane w1281: z or p lies on the device
            var x = coef_zpk_words(_lent_fields(a)[], CoefArray(zx.address, zx.count(), zx.dtype),
                                   CoefArray(px.address, np, px.dtype), k)
            var y = 0
            var flags = coef_zpk2tf(_lent_fields(a)[], x, rows, nz, np, len(k), count, y)
            _ = len(k)  # read by the upload, drained by the wait above
            var kinds = _fields_at(a)
            var b_at = y + 8 * (rows + 1)
            for which in range(2):  # small-loop(b, then a)
                var cplx = flags[0 if which == 0 else rows] != 0
                var dtype = FN_C128 if cplx else FN_F64
                kinds[].dtypes[which] = dtype
                var numbers = rows * (nz + 1) if which == 0 else np + 1
                var shape = List[Int]()
                if which == 0:
                    shape = b_shape.copy()
                else:
                    shape.append(np + 1)
                var dst = _out(a, which, shape^)
                coef_take(b_at if which == 0 else b_at + 16 * rows * (nz + 1), dst, numbers, 1 if cplx else 2, dtype)
            return
    var words_in = _roots_in(zx, String("z"), fname)
    var pw = _roots_in(px, String("p"), fname)
    for i in range(len(pw)):  # small-loop(the poles' words)
        words_in.append(pw[i])
    for i in range(len(k)):  # small-loop(the gains)
        words_in.append(k[i])
    var d = _design_program(DS_ZPK2TF, count)
    d.words[12] = Int64(rows)
    d.words[13] = Int64(nz)
    d.words[14] = Int64(np)
    d.words[15] = Int64(len(k))
    _design_input(d, words_in^)
    d.dst_words = List[UInt64](length=count, fill=0)
    d.words[2] = Int64(Int(d.dst_words.unsafe_ptr()))
    _design_run(a, d)
    var w = d.dst_words.copy()
    # b's dtype is decided by the FIRST row alone, as scipy.signal.zpk2tf decides it (result_type of poly(z[0]) and k;
    # a later complex row stored into a real b keeps its real parts, as numpy's assignment does)
    var b_cplx = w[0] != 0
    var a_cplx = w[rows] != 0
    var r = _fields_at(a)
    r[].dtypes[0] = FN_C128 if b_cplx else FN_F64
    r[].dtypes[1] = FN_C128 if a_cplx else FN_F64
    var bb = _F64P(unsafe_from_address=_out(a, 0, b_shape^))
    var at = rows + 1
    for i in range(rows * (nz + 1)):  # small-loop(b's coefficients: the door's PACK)
        if b_cplx:
            bb[unsafe_offset=2 * i] = dv(w[at + 2 * i])
            bb[unsafe_offset=2 * i + 1] = dv(w[at + 2 * i + 1])
        else:
            bb[unsafe_offset=i] = dv(w[at + 2 * i])
    at += 2 * rows * (nz + 1)
    var ab = _F64P(unsafe_from_address=_out(a, 1, [np + 1]))
    for i in range(np + 1):  # small-loop(a's coefficients)
        if a_cplx:
            ab[unsafe_offset=2 * i] = dv(w[at + 2 * i])
            ab[unsafe_offset=2 * i + 1] = dv(w[at + 2 * i + 1])
        else:
            ab[unsafe_offset=i] = dv(w[at + 2 * i])


def _zpk2sos_fn(a: FnIntPtr, q: FnIntPtr) raises:
    """`zpk2sos` -> sos (field 0, float64 (n_sections, 6)): scipy.signal.zpk2sos's pairings and analog form."""
    var fname = String("zpk2sos")
    var zx = fn_array(a, q, _A_X, _Q_X, _Q_DT1)
    var px = fn_array(a, q, _A_Y, _Q_Y, _Q_DT2)
    if zx.rank() > 1 or px.rank() > 1:
        raise Error("ValueError: mojolearn.signal.zpk2sos: z and p are 1-D, got " + fn_shape_text(zx.dims) + " and "
                    + fn_shape_text(px.dims))
    var k = fn_numbers(a[unsafe_offset=_A_LA], q[unsafe_offset=_Q_NA])
    if len(k) != 1:
        raise Error("ValueError: mojolearn.signal.zpk2sos: k is one real number, got " + String(len(k)) + " values")
    var analog = q[unsafe_offset=_Q_ANALOG] != 0
    var pairing = q[unsafe_offset=_Q_PAIRING]
    if pairing == -1:
        pairing = ZP_MINIMAL if analog else ZP_NEAREST
    if analog and pairing != ZP_MINIMAL:
        raise Error("ValueError: for analog zpk2sos conversion, pairing must be \"minimal\"")
    var nz = zx.count()
    var np = px.count()
    if pairing == ZP_MINIMAL and np < nz and nz + np > 0:
        raise Error("ValueError: for analog zpk2sos conversion, must have len(p)>=len(z)")
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if a[unsafe_offset=_A_PLACES] != 0:  # lane w1281: z or p lies on the device
            var x = coef_zpk_words(_lent_fields(a)[], CoefArray(zx.address, nz, zx.dtype), CoefArray(px.address, np, px.dtype), k)
            var y = 0
            var made = 0
            var status = coef_zpk2sos(_lent_fields(a)[], x, nz, np, pairing, analog, y, made)
            _ = len(k)  # read by the upload, drained by the wait above
            design_error(status)
            coef_take(y + 8, _out(a, 0, [made, 6]), 6 * made, 1, FN_F64)
            return
    var words_in = _roots_in(zx, String("z"), fname)
    var pw = _roots_in(px, String("p"), fname)
    for i in range(len(pw)):  # small-loop(the poles' words)
        words_in.append(pw[i])
    words_in.append(k[0])
    var rr = zpk2sos_slots(nz, np)
    var count = 1 + 6 * rr
    var d = _design_program(DS_ZPK2SOS, count)
    d.words[12] = Int64(nz)
    d.words[13] = Int64(np)
    d.words[14] = Int64(pairing)
    d.words[15] = Int64(1 if analog else 0)
    _design_input(d, words_in^)
    d.dst_words = List[UInt64](length=count, fill=0)
    d.words[2] = Int64(Int(d.dst_words.unsafe_ptr()))
    _design_run(a, d)
    var nsec = Int(d.dst_words[0])
    var sos = _F64P(unsafe_from_address=_out(a, 0, [nsec, 6]))
    for i in range(6 * nsec):  # small-loop(the sections' words: the door's PACK)
        sos[unsafe_offset=i] = dv(d.dst_words[1 + i])


def _sos2tf_fn(a: FnIntPtr, q: FnIntPtr) raises:
    """`sos2tf` -> b (field 0), a (1), float64: the sections' polynomials multiplied in order."""
    var s = fn_array(a, q, _A_B, _Q_B, -1)
    if s.rank() != 2 or s.dims[1] != 6:
        raise Error("ValueError: mojolearn.signal.sos2tf: sos must be shape (n_sections, 6), got "
                    + fn_shape_text(s.dims))
    var nsec = s.dims[0]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if _tables_there(a):  # lane w1281
            var y = 0
            var lengths = coef_sos2tf(_lent_fields(a)[], CoefArray(s.address, 6 * nsec, q[unsafe_offset=_Q_DTB]), y)
            for which in range(2):  # small-loop(b, then a)
                var length = Int(lengths[which])
                coef_take(y + 8 * (2 + which * (2 * nsec + 1)), _out(a, which, [length]), length, 1, FN_F64)
            return
    var count = 2 + 2 * (2 * nsec + 1)
    var d = _design_program(DS_SOS2TF, count)
    d.words[12] = Int64(nsec)
    _design_input(d, fn_numbers(s.address, 6 * nsec))
    d.dst_words = List[UInt64](length=count, fill=0)
    d.words[2] = Int64(Int(d.dst_words.unsafe_ptr()))
    _design_run(a, d)
    var w = d.dst_words.copy()
    for which in range(2):  # small-loop(b, then a)
        var length = Int(w[which])
        var dst = _F64P(unsafe_from_address=_out(a, which, [length]))
        for i in range(length):  # small-loop(the coefficients: the door's PACK)
            dst[unsafe_offset=i] = dv(w[2 + which * (2 * nsec + 1) + i])


def _integrate_fn(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, operation: Int) raises:
    """`trapezoid` / `simpson` -> result (field 0, float64, y's shape less the axis: a scalar for 1-D y) and
    `cumulative_trapezoid` -> res (float64, the axis n - 1 long, n with initial=0): THE X GEOMETRY, one INTEGRATE
    program. Lane w751: `romb` as trapezoid without x, `cumulative_simpson` as cumulative_trapezoid, which it is for
    fewer than three samples (SciPy's rule)."""
    var fname = String("trapezoid") if operation == _OP_TRAPEZOID else (
        String("simpson") if operation == _OP_SIMPSON else (String("romb") if operation == _OP_ROMB else (
            String("cumulative_simpson") if operation == _OP_CUMSIMPSON else String("cumulative_trapezoid"))))
    var cumulative = operation == _OP_CUMTRAPZ or operation == _OP_CUMSIMPSON
    var kind = INTEG_SIMPSON if operation == _OP_SIMPSON else INTEG_TRAPEZOID
    var yx = fn_array(a, q, _A_X, _Q_X, -1)
    var r = yx.rank()
    var axis = _axis(q[unsafe_offset=_Q_AXIS], r)
    var sig = _Sig(yx.address, yx.dims.copy(), axis)
    var n = sig.n
    var initial = False
    if cumulative:
        if n == 0:
            raise Error("ValueError: At least one point is required along `axis`.")
        if fn_given(q, _Q_CVAL_GIVEN):
            if f[unsafe_offset=_F_CVAL] != Float64(0) and operation == _OP_CUMTRAPZ:
                raise Error("ValueError: `initial` must be `None` or `0`.")
            initial = True
    var extra = List[Int64]()  # what the rule adds to the geometry (signal/integ_body.mojo)
    if operation == _OP_CUMSIMPSON:
        kind = INTEG_CUMULATIVE_SIMPSON
        extra.append(bitcast[DType.int64](f[unsafe_offset=_F_CVAL]))
    if operation == _OP_ROMB:
        kind = INTEG_ROMB
        extra = _romb_weights(n)
    if operation == _OP_SIMPSON and n == 0:
        raise Error("ValueError: mojolearn.integrate.simpson: at least one point is required along axis")
    var xx = fn_array(a, q, _A_Y, _Q_Y, -1)
    var has_x = xx.address != 0
    var g = List[Int64](length=3 + 2 * r, fill=Int64(0))
    g[0] = Int64(r)
    g[1] = Int64(axis)
    for d in range(r):  # small-loop(the axes)
        g[2 + d] = Int64(yx.dims[d])
    if has_x:
        var xr = xx.rank()
        if xr == 1:
            if xx.dims[0] != n:
                raise Error("ValueError: If given, length of x along axis must be the same as y.")
            g[2 + r + axis] = Int64(1)
        else:
            if xr != r and (cumulative or kind == INTEG_SIMPSON):
                raise Error("ValueError: If given, shape of x must be 1-D or the same as y.")
            if xr > r:
                raise Error("ValueError: mojolearn.integrate." + fname + ": x of shape " + fn_shape_text(xx.dims)
                            + " does not broadcast to y's shape " + fn_shape_text(yx.dims))
            var stride = 1
            var d = r - 1
            while d >= 0:  # small-loop(the axes, last first: x right-aligned, numpy's broadcast)
                var xd = d - (r - xr)
                if xd >= 0:
                    var ext = xx.dims[xd]
                    if ext != yx.dims[d] and ext != 1:
                        raise Error("ValueError: mojolearn.integrate." + fname + ": x of shape "
                                    + fn_shape_text(xx.dims) + " does not broadcast to y's shape "
                                    + fn_shape_text(yx.dims))
                    if (cumulative or kind == INTEG_SIMPSON) and d == axis and ext != n:
                        raise Error("ValueError: If given, length of x along axis must be the same as y.")
                    g[2 + r + d] = Int64(stride if ext == yx.dims[d] else 0)
                    stride *= ext
                d -= 1
        g[2 + 2 * r] = Int64(xx.count())
        if operation == _OP_CUMSIMPSON and n >= 3:
            if (a[unsafe_offset=_A_PLACES] & SIG_ON_SECOND) != 0:  # lane w910: x lies on the device
                comptime if not MEMBER_ROUTE_COLUMN_HOST:
                    if xx.count() > 0 and not sig_climbs_device(xx.address, xx.count(), n, Int(g[2 + r + axis])):
                        raise Error(_NOT_INCREASING)
            else:
                _check_increasing(xx.address, xx.count(), n, Int(g[2 + r + axis]))
    g.extend(extra.copy())
    var out_dims = List[Int]()
    var m = n - 1 + (1 if initial else 0)
    for d in range(r):  # small-loop(the axes)
        if d != axis:
            out_dims.append(yx.dims[d])
        elif cumulative:
            out_dims.append(m)
    var lines = sig.outer * sig.inner
    var total = lines * (m if cumulative else 1)
    var y = _out(a, 0, out_dims^)
    if total == 0:
        return  # an empty answer
    var job = _Job()
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(SIG_OP_INTEGRATE)
    job.words[1] = Int64(yx.address)
    job.words[2] = Int64(y)
    job.words[3] = Int64(Int(g.unsafe_ptr()))
    job.words[7] = Int64(sig.outer)
    job.words[8] = Int64(sig.inner)
    job.words[9] = Int64(n)
    job.words[10] = Int64(total)
    job.words[11] = Int64(kind)
    job.words[12] = Int64(1 if cumulative else 0)
    job.words[13] = Int64(1 if initial else 0)
    job.words[14] = Int64(1 if has_x else 0)
    job.words[19] = bitcast[DType.int64](f[unsafe_offset=_F_FS])
    job.words[20] = Int64(len(extra))
    job.words[22] = Int64(xx.address)
    _run(a, job)
    _ = len(g)  # read by RUN


def _romb_weights(n: Int) raises -> List[Int64]:
    """romb's weight of each level of samples (signal/integ_body.mojo THE TERMS), dx = 1, as float64 bits: Romberg's
    table run on the levels themselves. Row i of its first column halves the row above and adds the level's samples
    times (n - 1) / 2^i; each later column is SciPy's `prev + (prev - above) / (4^j - 1)`."""
    var k = 0
    while (1 << k) < n - 1:  # small-loop(the levels)
        k += 1
    if n < 2 or (1 << k) != n - 1:
        raise Error("ValueError: Number of samples must be one plus a non-negative power of 2.")
    var above = List[Float64](length=(k + 1) * (k + 1), fill=0.0)  # a row's entries, k + 1 level weights each
    above[0] = Float64(n - 1) / 2.0
    for i in range(1, k + 1):  # small-loop(the table's rows)
        var row = List[Float64](length=(k + 1) * (k + 1), fill=0.0)
        for l in range(i):  # small-loop(the levels)
            row[l] = above[l] / 2.0
        row[i] = Float64((n - 1) >> i)
        for j in range(1, i + 1):  # small-loop(the table's columns)
            var under = Float64((1 << (2 * j)) - 1)
            for l in range(i + 1):  # small-loop(the levels)
                var last = row[(j - 1) * (k + 1) + l]
                row[j * (k + 1) + l] = last + (last - above[(j - 1) * (k + 1) + l]) / under
        above = row^
    var weights = List[Int64](capacity=k + 1)
    for l in range(k + 1):  # small-loop(the levels)
        weights.append(bitcast[DType.int64](above[k * (k + 1) + l]))
    return weights^


comptime _NOT_INCREASING = "ValueError: Input x must be strictly increasing."


def _check_increasing(address: Int, count: Int, n: Int, step: Int) raises:
    """SciPy's refusal of an x that does not increase along the axis (cumulative_simpson), over the host's cores: `count`
    words, `step` from one sample to the next."""
    var x = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
    var block = n * step  # the words of a whole axis
    var chunk = 65536
    var tasks = (count + chunk - 1) // chunk
    var bad = List[Int](length=max(tasks, 1), fill=0)

    def scan(t: Int) {imm x, mut bad, imm block, imm step, imm count, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # admission: this task's sample points
            if i % block >= step and not (x[unsafe_offset=i] > x[unsafe_offset=i - step]):
                bad[t] = 1

    host_parallelize(scan, tasks, 16 * count)  # a word: a remainder, a second load and the compares
    for t in range(tasks):  # small-loop(the tasks' answers)
        if bad[t] != 0:
            raise Error(_NOT_INCREASING)


def _fields(operation: Int) -> FnResult:
    """The RESULT fields of `operation`: the schema's `"entry": true` outputs of the function, in its order (`which`
    indexes them; core/schema/functions/signal.json). wavedec declares its "coeffs_<i>" fields as it makes them."""
    var names = List[String]()
    var dtypes = List[Int]()
    if operation == _OP_LFILTER or operation == _OP_SOSFILT:
        names = [String("y"), String("zf")]
        dtypes = [FN_F32, FN_F32]
    elif (operation == _OP_FILTFILT or operation == _OP_SOSFILTFILT or operation == _OP_UPFIRDN
          or operation == _OP_RESAMPLE_POLY or operation == _OP_IDWT or operation == _OP_DECIMATE):
        names = [String("y")]
        dtypes = [FN_F32]
    elif operation == _OP_GET_WINDOW or operation == _OP_FIRWIN or operation == _OP_LFILTER_ZI or operation == _OP_SOSFILT_ZI:
        names = [String("out")]
        dtypes = [FN_F64]
    elif operation == _OP_BUTTER or operation == _OP_CHEBY1 or operation == _OP_CHEBY2:
        names = [String("b"), String("a"), String("z"), String("p"), String("k"), String("sos")]
        dtypes = [FN_F64, FN_F64, FN_C128, FN_C128, FN_F64, FN_F64]
    elif operation == _OP_WELCH or operation == _OP_PERIODOGRAM:
        names = [String("f"), String("Pxx")]
        dtypes = [FN_F64, FN_F32]
    elif operation == _OP_COHERENCE:
        names = [String("f"), String("Cxy")]
        dtypes = [FN_F64, FN_F32]
    elif operation == _OP_STFT:
        names = [String("f"), String("t"), String("Zxx")]
        dtypes = [FN_F64, FN_F64, FN_C64]
    elif operation == _OP_ISTFT:
        names = [String("t"), String("x")]
        dtypes = [FN_F64, FN_F32]
    elif operation == _OP_SPECTROGRAM:
        names = [String("f"), String("t"), String("Sxx")]
        dtypes = [FN_F64, FN_F64, FN_F32]
    elif operation == _OP_CSD:
        names = [String("f"), String("Pxy")]
        dtypes = [FN_F64, FN_C64]
    elif operation == _OP_DWT:
        names = [String("cA"), String("cD")]
        dtypes = [FN_F32, FN_F32]
    elif operation == _OP_WAVEREC:
        names = [String("out")]
        dtypes = [FN_F32]
    elif operation == _OP_CWT:
        names = [String("coefs"), String("frequencies")]
        dtypes = [FN_F32, FN_F64]
    elif operation == _OP_CUSUM:
        names = [String("s_pos"), String("s_neg")]
        dtypes = [FN_F32, FN_F32]
    elif operation == _OP_BOCPD:
        names = [String("R"), String("maxes")]
        dtypes = [FN_F64, FN_I64]
    elif operation == _OP_DETREND:
        names = [String("ret")]
        dtypes = [FN_F32]
    elif operation == _OP_CONVOLVE or operation == _OP_CORRELATE:
        # the dtype is decided per call (`_conv_fn`: float32, or the integers' int64 / int32 / bool; the schema's
        # "entry" dtype, lane w671)
        names = [String("out")]
        dtypes = [FN_F32]
    elif operation == _OP_ZPK2TF or operation == _OP_SOS2TF:
        # zpk2tf's dtypes are decided per call (float64, or complex128 for roots without conjugates: the schema's
        # "entry" dtype); sos2tf's are float64
        names = [String("b"), String("a")]
        dtypes = [FN_F64, FN_F64]
    elif operation == _OP_ZPK2SOS:
        names = [String("sos")]
        dtypes = [FN_F64]
    elif operation == _OP_TRAPEZOID or operation == _OP_SIMPSON or operation == _OP_ROMB:
        names = [String("result")]
        dtypes = [FN_F64]
    elif operation == _OP_CUMTRAPZ or operation == _OP_CUMSIMPSON:
        names = [String("res")]
        dtypes = [FN_F64]
    return FnResult(names^, dtypes^)


def _serve(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
    """The function `operation` names, over the entry's own address words."""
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
    elif operation == _OP_DETREND:
        _detrend_fn(a, q)
    elif operation == _OP_CONVOLVE or operation == _OP_CORRELATE:
        _conv_fn(a, q, operation == _OP_CORRELATE)
    elif operation == _OP_ZPK2TF:
        _zpk2tf_fn(a, q)
    elif operation == _OP_ZPK2SOS:
        _zpk2sos_fn(a, q)
    elif operation == _OP_SOS2TF:
        _sos2tf_fn(a, q)
    elif operation >= _OP_TRAPEZOID and operation <= _OP_CUMSIMPSON:
        _integrate_fn(a, q, f, operation)
    elif operation == _OP_DECIMATE:
        _decimate(a, q)
    elif operation == _OP_COHERENCE:
        _coherence(a, q, f)
    else:
        raise Error("RuntimeError: unknown signal function " + String(operation))


def signal_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The signal functions' typed entry (module note). One call per public call: the request's own address words
    copied once with slot 3 = this call's FnResult, the operation, then the RESULT minted. An array lent on the device
    (lane w890): slots 10 and 11 say so, and the call's work runs on the session's queue."""
    try:
        if (na != SIGNAL_FN_ADDRESSES or np != SIGNAL_FN_INTS or nf != SIGNAL_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: signal function entry: the request layout differs")
        var fields = _fields(operation)
        var own = fn_own_addresses(aa, na, _A_ALLOC, Int(MutPointer(to=fields)))
        var a = FnIntPtr(unsafe_from_address=Int(own.unsafe_ptr()))
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        # scipy.integrate's sample integrals compute in float64: a float32 (or int32) tensor lent on the device is widened there,
        # exactly, by one launch an array (core/lent_wide.mojo): y (address 0) and x (address 1), each its rank with the
        # extents behind it. A call of theirs that lends neither makes two bit tests; every other operation one compare
        var wide = LentWide(Int(own.unsafe_ptr()), na, pp, np)
        if operation >= _OP_TRAPEZOID and operation <= _OP_CUMSIMPSON:
            wide.ranked(_A_X, _Q_DT1, _Q_X)
            wide.ranked(_A_Y, _Q_DT2, _Q_Y)
            a = FnIntPtr(unsafe_from_address=wide.aa)
            q = FnIntPtr(unsafe_from_address=wide.pp)
        var places = _places(operation, a, q)
        if places == 0:
            _serve(operation, a, q, f)
        else:
            _serve_lent(operation, a, q, f, places, fields)
        wide.keep()  # its words, and the request it copied, are read by the run above
        _ = len(own)  # read through `a` above
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def _serve_lent(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, places: Int, mut fields: FnResult) raises:
    """`_serve` of a call that was lent an array on the device: every program on the session's queue, which the family's
    context is (core/session_queue.mojo: nothing is lent for the call, lane w898), every field made on the device and moved
    into the RESULT after the last program's wait. A GPU column's."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var stay = LentAnswers(True)
        a[unsafe_offset=_A_LENT] = Int(MutPointer(to=stay))
        a[unsafe_offset=_A_PLACES] = places
        _serve(operation, a, q, f)
        stay.give(fields)
