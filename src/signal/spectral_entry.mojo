# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPECTRAL ESTIMATORS' FUNCTION ENTRY (lane new-signal, 2026-12-06): one Python-free `NativeDescriptorCall` per
column for the public functions signal.windows.dpss (SciPy's module; lane w671), signal.psd_array_multitaper (MNE),
signal.multitaper_ftest (Thomson's harmonic F-test), signal.lombscargle (SciPy, with frequency_unit),
signal.lombscargle_model and signal.lombscargle_false_alarm_probability (astropy). The host entry
(signal/host/spectral_entry_host.mojo `signal_spectral_host_v1`) runs the host column, the device entry
(signal/device/spectral_entry_device.mojo `signal_spectral_device_v1`) the GPU columns; both decode the request here
and run the same bodies (bits: the host column and every GPU column agree word for word: the float64 designs and the
Lomb-Scargle words through core/d64_words.mojo, the float32 estimates through signal/sig_body.mojo's pinned forms).

THE OPERATION WORD: SPECTRAL_OP_* below (the C path never sets an ADMITTED bit; every refusal runs here).
THE REQUEST (all words borrowed until return): SPECTRAL_ADDRESSES addresses, SPECTRAL_INTS ints, SPECTRAL_FLOATS
floats (binary64), per operation:
  DPSS          no address: the RESULT holds the tapers and the ratios (`spectral_dpss_fields`)
                i0 M, i1 Kmax (DPSS_WORD_NONE: None), i2 sym, i3 norm (DPSS_WORD_NONE None, DPSS_NORM_WORD_* the
                spellings, else the int given: 2 the l2 norm, any other refused), i4 return_ratios, i7 the caller keeps
                them on the device (SPECTRAL_DPSS_STAYS; the schema's "device_answers");  f0 NW
  MULTITAPER,   a0 x (F32, S x T), a1 the estimate out (F32: power S x F; complex S x K' x F x 2; F-test S x F),
  FTEST         a2 freqs out (F64, F), a3 weights out (F64, K'; F-test: the amplitudes F32 S x F x 2), a4 sizes out
                (I64: [F, K'])
                i0 S, i1 T, i2 adaptive, i3 low_bias, i4 normalization (0 'length', 1 'full'), i5 output (0 'power',
                1 'complex'), i6 remove_dc, i7 max_iter, i8 bandwidth given (0: None), i9 estimate capacity,
                i10 freqs capacity, i11 weights (amplitudes) capacity;  f0 sfreq, f1 fmin, f2 fmax, f3 bandwidth
  LOMBSCARGLE   a0 x, a1 y, a2 freqs, a3 weights (0: None), a4 out (F64: F, or F complex128 for 'amplitude': the
                (re, im) float64 words; lane w671)
                i0 N, i1 F, i2 precenter, i3 normalize (0 'power', 1 'normalize', 2 'amplitude'), i4 floating_mean,
                i5 frequency_unit (0 'angular', 1 'cycles'), i6 out capacity
  LS_MODEL      a0 x, a1 y, a2 x_fit, a3 weights, a4 out (F64, M);  i0 N, i1 M, i2 precenter, i4 floating_mean,
                i5 frequency_unit, i6 capacity;  f0 the frequency
  LS_FAP        a0 x, a1 y (0: None; read by the bootstrap), a2 power, a3 dy (0: None), a4 out (F64, P);  i0 N, i1 P,
                i2 the bootstrap's replicates, i3 its seed, i5 frequency_unit, i6 capacity, i7 method (LS_FAP_*),
                i8 the power's normalization (LS_NORM_FAP_*);  f0 fmax
  every one but DPSS: i12 .. i15 the dtype words of the arrays at a0, a1, a2 and a3, whose device bit says where each lies
AN ARRAY ON THE DEVICE (lane w910; the schema's "device_read"): it is read where it lies, and an output for which the call
packed address 0 is a field of the RESULT the device entry mints (signal/estimate_lent.mojo). lombscargle's x, y and freqs
are tested finite here (they are float64, which the call core tests on the host alone).
THE WARNING BITS (multitaper.mojo MT_WARN_*: the adapters raise MNE's RuntimeWarnings from them, texts in
SPECTRAL_WARNING_TEXTS) go to a6 (psd_array_multitaper; 0: the operation has none).
THE RESULT WORD: that RESULT's handle, dpss's on every column; 0 for a call whose outputs all had a buffer.
Cost: the decode is a handful of word reads once per call; nothing here is in a loop over data."""
from std.memory import bitcast
from core.d64_words import dw, dv
from core.device_lent import LENT_INFINITE, LENT_NAN, LENT_NEGATIVE, LENT_POSITIVE, LENT_ZERO, LentAnswers, lent_marks
from core.device_write import on_device
from core.fn_entry_kit import FN_F64, FnResult
from core.host_finite_scan import host_all_finite_f64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from std.math import isnan
from signal.dpss import DPSS_NORM_L2, DPSS_NORM_APPROXIMATE, DPSS_NORM_SUBSAMPLE
from signal.multitaper import MT_OUTPUT_POWER, MT_OUTPUT_COMPLEX, mt_plan, mt_low_bias
from signal.host.mt_host import MtRequest, MT_OUTPUT_FTEST
from signal.host.dpss_host import dpss_host
from signal.design_words import DW, LS_FAP_BOOTSTRAP
from signal.host.ls_host import LsRequest, LS_OP_PERIODOGRAM, LS_OP_MODEL, LS_OP_FAP
from signal.spectral_admit import (
    dpss_admit, ls_admit_shapes, ls_admit_weights, ls_admit_dy, ls_admit_fap, mt_admit,
)

comptime SIGNAL_SPECTRAL_ABI = "mojolearn.signal.spectral.v1"
comptime SPECTRAL_OP_DPSS = 0
comptime SPECTRAL_OP_MULTITAPER = 1
comptime SPECTRAL_OP_FTEST = 2
comptime SPECTRAL_OP_LOMBSCARGLE = 3
comptime SPECTRAL_OP_LS_MODEL = 4
comptime SPECTRAL_OP_LS_FAP = 5
comptime SIGNAL_SPECTRAL_OPERATION_COUNT = 6
#: a5 is the size call's dims (audit-new-csp: SN-SIZE of audit-p3-f6b, psd_array_multitaper / multitaper_ftest)
#: a6 the warning bits (lane w910: they were the result word, which is the RESULT's handle now)
comptime SIGNAL_SPECTRAL_ADDRESSES = 7
comptime SPECTRAL_WARN_ADDRESS = 6
#: THE SIZE CALL (core/function_call.mojo FUNCTION_SIZE_OPERATION = 1 << 24): operation + SPECTRAL_SIZE_OP asks for
#: the dims only the entry decides (the kept frequencies f; the kept tapers k of output='complex'), words only
comptime SPECTRAL_SIZE_OP = 16777216
comptime SPECTRAL_SIZES_ADDRESS = 5
#: i12 .. i15 the arrays' dtype words (lane w910); no int of the schema is a union's word, which would count from here
comptime SIGNAL_SPECTRAL_INTS = 16
comptime SPECTRAL_DTYPE0 = 12
comptime SPECTRAL_DPSS_STAYS = 7
comptime SIGNAL_SPECTRAL_FLOATS = 4

#: The operation list a later tool reads to generate adapters (code, public name, the float words' parameters).
comptime SIGNAL_SPECTRAL_OPERATIONS = "0 dpss NW;1 psd_array_multitaper sfreq;2 multitaper_ftest sfreq;3 lombscargle -;4 lombscargle_model frequency;5 lombscargle_false_alarm_probability fmax"

#: The warning texts of the result word's bits (MNE's own; bit 1, 2, 4)
comptime SPECTRAL_WARNING_TEXTS = "1 RuntimeWarning: Not adaptively combining the spectral estimators due to a low number of tapers (< 3).;2 RuntimeWarning: Could not properly use low_bias, keeping lowest-bias taper;4 RuntimeWarning: Iterative multi-taper PSD computation did not converge."

#: dpss's None (Kmax, norm) and norm's two spellings in the request (core/schema/functions/signal_spectral.json
#: `none` / `spellings`): words an int argument is not expected to take, so an int Kmax or norm reaches the decode as
#: itself and gets SciPy's refusal (-2^63, -2^62, -1.5 x 2^62: exact in the reader's float64 codes)
comptime DPSS_WORD_NONE = Int.MIN
comptime DPSS_NORM_WORD_APPROXIMATE = -4611686018427387904
comptime DPSS_NORM_WORD_SUBSAMPLE = -6917529027641081856

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct SpectralWords(Movable):
    """The request's three spans, read in place."""
    var a: _IntP
    var q: _IntP
    var f: _F64P

    def __init__(out self, aa: Int, pp: Int, ff: Int):
        self.a = _IntP(unsafe_from_address=aa)
        self.q = _IntP(unsafe_from_address=pp)
        self.f = _F64P(unsafe_from_address=ff)


def spectral_layout_check(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    if (na != SIGNAL_SPECTRAL_ADDRESSES or np != SIGNAL_SPECTRAL_INTS or nf != SIGNAL_SPECTRAL_FLOATS or not aa
            or not pp or not ff or not result):
        raise Error("RuntimeError: signal spectral entry: the request layout differs")
    if operation < 0 or operation >= SIGNAL_SPECTRAL_OPERATION_COUNT:
        raise Error("RuntimeError: unknown signal spectral operation " + String(operation))


def _need(capacity: Int, words: Int, what: String) raises:
    if capacity < words:
        raise Error("RuntimeError: signal spectral entry: " + what + " needs " + String(words) + " words, the buffer "
                    + "holds " + String(capacity))


struct DpssCall(Movable):
    """A decided dpss call."""
    var m: Int
    var nw: UInt64
    var kmax: Int
    var norm: Int
    var sym: Bool
    var ratios: Bool
    var dst: Int
    var rdst: Int

    def __init__(out self):
        self.m = 0
        self.nw = 0
        self.kmax = 1
        self.norm = DPSS_NORM_APPROXIMATE
        self.sym = True
        self.ratios = False
        self.dst = 0
        self.rdst = 0


def spectral_dpss_decode(w: SpectralWords) raises -> DpssCall:
    """scipy.signal.windows.dpss(M, NW, Kmax=None, sym=True, norm=None, return_ratios=False): norm None is
    'approximate' with Kmax None and 2 with Kmax given (SciPy's rule). The words: Kmax DPSS_WORD_NONE for None,
    else the int; norm DPSS_WORD_NONE, DPSS_NORM_WORD_APPROXIMATE, DPSS_NORM_WORD_SUBSAMPLE, else the int as given
    (int_code), refused unless 2 (AUDIT FIX, audit-new-signal: None was -1 and the spellings 0 / 1, so Kmax=-1 read as
    None and norm=-1 / 0 / 1 as None / 'approximate' / 'subsample', where SciPy refuses all of them)."""
    var c = DpssCall()
    c.m = w.q[unsafe_offset=0]
    var has_kmax = w.q[unsafe_offset=1] != DPSS_WORD_NONE
    var nw = w.f[unsafe_offset=0]
    var word = w.q[unsafe_offset=3]
    var norm = DPSS_NORM_L2
    if word == DPSS_WORD_NONE:
        norm = DPSS_NORM_APPROXIMATE if not has_kmax else DPSS_NORM_L2
    elif word == DPSS_NORM_WORD_APPROXIMATE:
        norm = DPSS_NORM_APPROXIMATE
    elif word == DPSS_NORM_WORD_SUBSAMPLE:
        norm = DPSS_NORM_SUBSAMPLE
    elif word != 2 and c.m > 1:
        # SciPy's order: after `_len_guards` (M <= 1 returns ones before it), before Kmax and NW; its f-string
        # prints str(norm)
        raise Error("ValueError: norm must be one of (2, 'approximate', 'subsample'), got " + String(word))
    dpss_admit(c.m, nw, w.q[unsafe_offset=1], has_kmax)
    c.kmax = w.q[unsafe_offset=1] if has_kmax else 1
    c.nw = dw(nw)
    c.sym = w.q[unsafe_offset=2] != 0
    c.norm = norm
    c.ratios = w.q[unsafe_offset=4] != 0
    return c^


def spectral_dpss_fields(w: SpectralWords, mut c: DpssCall, mut stay: LentAnswers) raises -> FnResult:
    """The fields of a decided dpss call, named as the row's outputs, and in `c` where their words are written: `window` (M,) of
    Kmax None, else `windows` (Kmax, M), then `ratios` (Kmax,) where they are asked for. Where `stay` says so they are device
    memory, which the caller hands to the RESULT."""
    var names: List[String] = [String("window"), String("windows"), String("ratios")]
    var r = FnResult(names^, List[Int](length=3, fill=FN_F64))
    var length = max(c.m, 0)
    if w.q[unsafe_offset=1] == DPSS_WORD_NONE:
        c.dst = stay.alloc(r, 0, [length])
    else:
        c.dst = stay.alloc(r, 1, [c.kmax, length])
    if c.ratios:
        c.rdst = stay.alloc(r, 2, [c.kmax])
    return r^


@always_inline
def spectral_there(w: SpectralWords) -> Int:
    """Which of the arrays at a0 .. a3 lie on the device, a bit each: one test of the four dtype words together in an
    ordinary call."""
    if not on_device(w.q[unsafe_offset=SPECTRAL_DTYPE0] | w.q[unsafe_offset=SPECTRAL_DTYPE0 + 1] | w.q[unsafe_offset=SPECTRAL_DTYPE0 + 2] | w.q[unsafe_offset=SPECTRAL_DTYPE0 + 3]):
        return 0
    var there = 0
    for k in range(4):  # small-loop(the request's four arrays)
        if on_device(w.q[unsafe_offset=SPECTRAL_DTYPE0 + k]) and w.a[unsafe_offset=k] != 0:
            there |= 1 << k
    return there


def _lent_f64_marks(address: Int, count: Int) raises -> Int:
    """`lent_marks` of `count` float64 words on the device."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: signal spectral entry: a device array in the CPU library")
    else:
        return lent_marks[DType.uint64](sequence_ctx(), address, count)


def _finite_or_refuse(address: Int, count: Int, lies: Bool, name: StaticString) raises:
    """lombscargle's finite rule of one float64 array, tested where it lies."""
    var finite: Bool
    if lies:
        finite = (_lent_f64_marks(address, count) & (LENT_NAN | LENT_INFINITE)) == 0
    else:
        finite = host_all_finite_f64(_F64P(unsafe_from_address=address), count)
    if not finite:
        raise Error("ValueError: lombscargle(): " + String(name) + " must be finite")


def _weights_admit(address: Int, count: Int, lies: Bool) raises:
    """`ls_admit_weights`' rule, tested where the weights lie: none negative or NaN, and one above zero."""
    if not lies:
        ls_admit_weights(_F64P(unsafe_from_address=address), count)
        return
    var marks = _lent_f64_marks(address, count)
    if (marks & (LENT_NAN | LENT_NEGATIVE)) != 0 or (marks & LENT_POSITIVE) == 0:
        raise Error("ValueError: Parameter weights must have only non-negative entries which sum to a positive value!")


def _dy_admit(address: Int, count: Int, lies: Bool) raises:
    """`ls_admit_dy`'s rule, tested where the uncertainties lie: finite and above zero. The zeros are asked of finite words,
    so after the other marks; both once per call that was lent them."""
    if not lies:
        ls_admit_dy(_F64P(unsafe_from_address=address), count)
        return
    var refused = (_lent_f64_marks(address, count) & (LENT_NAN | LENT_INFINITE | LENT_NEGATIVE)) != 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if not refused:
            refused = (lent_marks[DType.uint64, True](sequence_ctx(), address, count) & LENT_ZERO) != 0
    if refused:
        raise Error("ValueError: lombscargle_false_alarm_probability: dy must be finite and positive")


def spectral_mt_decode(operation: Int, w: SpectralWords) raises -> MtRequest:
    """`spectral_mt_decode` of a call whose frequencies have a buffer."""
    var freqs = List[Float64]()
    return spectral_mt_decode(operation, w, freqs)


def spectral_mt_decode(operation: Int, w: SpectralWords, mut freqs: List[Float64]) raises -> MtRequest:
    """psd_array_multitaper(x, sfreq, fmin=0.0, fmax=inf, bandwidth=None, adaptive=False, low_bias=True,
    normalization='length', remove_dc=True, output='power', n_jobs=None, *, max_iter=150, verbose=None) and the
    F-test: the plan (MNE's refusals) and the sizes into a4 = [F, K'] after the run (the caller's buffers hold the
    bounds: F <= T // 2 + 1, K' <= int(2 NW)). The kept frequencies go to a2, or into `freqs` when the call has no buffer
    for them."""
    var r = MtRequest()
    r.signals = w.q[unsafe_offset=0]
    r.n_times = w.q[unsafe_offset=1]
    var sfreq = w.f[unsafe_offset=0]
    r.max_iter = w.q[unsafe_offset=7]
    mt_admit(r.signals, r.n_times, sfreq, r.max_iter)
    # bandwidth None: its absent-value flag int 8 is 0 (the schema's `none_flag_word`: 8)
    # lane AUDIT-W2-CORE: the JSON now packs bandwidth's none flag at int 8; read the flag, never the NaN sentinel
    var plan = mt_plan(r.n_times, sfreq, w.q[unsafe_offset=8] != 0, w.f[unsafe_offset=3], w.f[unsafe_offset=1], w.f[unsafe_offset=2])
    r.x = w.a[unsafe_offset=0]
    r.half_nbw = plan.half_nbw
    r.kmax = plan.kmax
    r.adaptive = w.q[unsafe_offset=2] != 0
    r.low_bias = w.q[unsafe_offset=3] != 0
    r.sfreq_div = Float32(sfreq) if w.q[unsafe_offset=4] == 1 else Float32(0)
    r.output = MT_OUTPUT_FTEST if operation == SPECTRAL_OP_FTEST else w.q[unsafe_offset=5]
    r.remove_dc = w.q[unsafe_offset=6] != 0
    r.f_lo = plan.f_lo
    r.nf = plan.nf
    r.y = w.a[unsafe_offset=1]
    # capacities count ELEMENTS (a complex64 element is one (re, im) pair; core/function_call.mojo sizes every dtype
    # so). The complex spectra hold the KEPT tapers (the size call's k, known exactly there): the runner checks
    # them once low_bias has chosen (MtRequest.y_capacity / weights_capacity; AUDIT FIX, audit-new-csp: this
    # demanded 2 S Kmax F words, more than an exactly sized complex64 result holds, and a weights buffer for
    # output='power', which returns none)
    var est = r.signals * plan.nf
    if r.output == MT_OUTPUT_COMPLEX:
        est = r.signals * plan.nf  # the least (one kept taper); the runner checks S K' F
        r.y_capacity = w.q[unsafe_offset=9]
    _need(w.q[unsafe_offset=9], est, "the estimate")
    _need(w.q[unsafe_offset=10], plan.nf, "freqs")
    if r.output == MT_OUTPUT_FTEST:
        _need(w.q[unsafe_offset=11], r.signals * plan.nf, "the amplitudes")
        r.amp = w.a[unsafe_offset=3]
    elif r.output == MT_OUTPUT_COMPLEX:
        r.weights = w.a[unsafe_offset=3]
        r.weights_capacity = w.q[unsafe_offset=11] if w.a[unsafe_offset=3] != 0 else -1
    if w.a[unsafe_offset=2] == 0:
        freqs = plan.freqs.copy()
        return r^
    var fd = _F64P(unsafe_from_address=w.a[unsafe_offset=2])
    for i in range(plan.nf):  # small-loop(the kept frequencies, once per call)
        fd[unsafe_offset=i] = plan.freqs[i]
    return r^


def spectral_size(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int) raises:
    """The size call (audit-new-csp; module constants): psd_array_multitaper's and multitaper_ftest's f (mt_plan's
    mask; dims s, t, f, k) and, for output='complex', k = the tapers low_bias keeps (the DPSS concentrations decide
    it: designed here once more, the price of an exact taper axis before the call; ANDREW'S CALL 1 of
    audit-new-signal, a cheaper concentration form, removes it). The run's refusals on these words first, in its
    words. Once per call."""
    if (na != SIGNAL_SPECTRAL_ADDRESSES or np != SIGNAL_SPECTRAL_INTS or nf != SIGNAL_SPECTRAL_FLOATS or not aa or not pp
            or not ff):
        raise Error("RuntimeError: signal spectral entry: the size call's layout differs")
    if operation != SPECTRAL_OP_MULTITAPER and operation != SPECTRAL_OP_FTEST:
        raise Error("RuntimeError: signal spectral entry: operation " + String(operation) + " has no size call")
    var w = SpectralWords(aa, pp, ff)
    var dims = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=w.a[unsafe_offset=SPECTRAL_SIZES_ADDRESS])
    var n_times = w.q[unsafe_offset=1]
    mt_admit(w.q[unsafe_offset=0], n_times, w.f[unsafe_offset=0], w.q[unsafe_offset=7])
    # lane AUDIT-W2-CORE: bandwidth given is the none flag int 8 (the schema's `none_flag_word`), not a NaN test
    var plan = mt_plan(n_times, w.f[unsafe_offset=0], w.q[unsafe_offset=8] != 0, w.f[unsafe_offset=3], w.f[unsafe_offset=1], w.f[unsafe_offset=2])
    dims[unsafe_offset=2] = Int64(plan.nf)
    if operation == SPECTRAL_OP_MULTITAPER:
        var k = plan.kmax
        if w.q[unsafe_offset=5] == MT_OUTPUT_COMPLEX and w.q[unsafe_offset=3] != 0 and n_times > 1:
            var tap = List[UInt64](length=max(plan.kmax * n_times, 1), fill=0)
            var rat = List[UInt64](length=max(plan.kmax, 1), fill=0)
            dpss_host(n_times, dw(plan.half_nbw), plan.kmax, DPSS_NORM_L2, False, True,
                      DW(unsafe_from_address=Int(tap.unsafe_ptr())), DW(unsafe_from_address=Int(rat.unsafe_ptr())))
            _ = tap^
            var ratios = List[Float64]()
            for i in range(plan.kmax):  # small-loop(the tapers)
                ratios.append(dv(rat[i]))
            var kept = List[Int]()
            _ = mt_low_bias(ratios, True, kept)
            k = len(kept)
        dims[unsafe_offset=3] = Int64(k)


def spectral_mt_finish(r: MtRequest, w: SpectralWords, result: Int):
    """The sizes [F, K'], the warning bits where the request has a word for them, and the result word: 0, no RESULT."""
    var sizes = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=w.a[unsafe_offset=4])
    sizes[unsafe_offset=0] = Int64(r.nf)
    sizes[unsafe_offset=1] = Int64(r.kk)
    if w.a[unsafe_offset=SPECTRAL_WARN_ADDRESS] != 0:
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=w.a[unsafe_offset=SPECTRAL_WARN_ADDRESS])[] = Int64(r.warn)
    _IntP(unsafe_from_address=result)[] = 0


def spectral_ls_decode(operation: Int, w: SpectralWords) raises -> LsRequest:
    """lombscargle / lombscargle_model / lombscargle_false_alarm_probability: SciPy's (and astropy's) refusals."""
    var r = LsRequest()
    r.x = w.a[unsafe_offset=0]
    r.n = w.q[unsafe_offset=0]
    r.unit = w.q[unsafe_offset=5]
    r.dst = w.a[unsafe_offset=4]
    r.there = spectral_there(w)
    var has_w = w.a[unsafe_offset=3] != 0
    r.weights = w.a[unsafe_offset=3]
    if operation == SPECTRAL_OP_LOMBSCARGLE:
        r.op = LS_OP_PERIODOGRAM
        r.y = w.a[unsafe_offset=1]
        r.freqs = w.a[unsafe_offset=2]
        r.nfreq = w.q[unsafe_offset=1]
        ls_admit_shapes(r.n, r.n, r.n, has_w, r.nfreq)
        _finite_or_refuse(r.x, r.n, r.there & 1 != 0, "x")
        _finite_or_refuse(r.y, r.n, r.there & 2 != 0, "y")
        _finite_or_refuse(r.freqs, r.nfreq, r.there & 4 != 0, "freqs")
        if has_w:
            _weights_admit(w.a[unsafe_offset=3], r.n, r.there & 8 != 0)
        r.precenter = w.q[unsafe_offset=2] != 0
        r.norm = w.q[unsafe_offset=3]
        r.floating = w.q[unsafe_offset=4] != 0
        # lane w671 (T6): 'amplitude' is complex128 (f,) as SciPy's (scipy/signal/_spectral_py.py lombscargle
        # returns a complex array); a capacity counts ELEMENTS (the schema note), one complex128 = the kernel's
        # (re, im) float64 pair, so both forms need f elements
        _need(w.q[unsafe_offset=6], r.nfreq, "the periodogram")
    elif operation == SPECTRAL_OP_LS_MODEL:
        r.op = LS_OP_MODEL
        r.y = w.a[unsafe_offset=1]
        r.t_fit = w.a[unsafe_offset=2]
        r.n_fit = w.q[unsafe_offset=1]
        ls_admit_shapes(r.n, r.n, r.n, has_w, 1)
        if has_w:
            _weights_admit(w.a[unsafe_offset=3], r.n, r.there & 8 != 0)
        r.precenter = w.q[unsafe_offset=2] != 0
        r.floating = w.q[unsafe_offset=4] != 0
        r.freq = dw(w.f[unsafe_offset=0])
        _need(w.q[unsafe_offset=6], r.n_fit, "the model")
    else:
        r.op = LS_OP_FAP
        r.power = w.a[unsafe_offset=2]
        r.n_power = w.q[unsafe_offset=1]
        r.method = w.q[unsafe_offset=7]
        r.fap_norm = w.q[unsafe_offset=8]
        ls_admit_fap(r.n, r.method, r.fap_norm, w.a[unsafe_offset=1] != 0, w.q[unsafe_offset=2])
        if has_w:
            _dy_admit(w.a[unsafe_offset=3], r.n, r.there & 8 != 0)
        if r.method == LS_FAP_BOOTSTRAP:
            r.y = w.a[unsafe_offset=1]
            r.boots = w.q[unsafe_offset=2]
            r.seed = w.q[unsafe_offset=3]
        r.fmax = dw(w.f[unsafe_offset=0])
        r.floating = True
        _need(w.q[unsafe_offset=6], r.n_power, "the probabilities")
    return r^
