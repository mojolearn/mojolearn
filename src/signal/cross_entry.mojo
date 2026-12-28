# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CROSS-SPECTRAL, TIME-FREQUENCY, JACKKNIFE AND COVARIANCE FUNCTIONS' ENTRY (lane new-csp, 2026-12-06): one
Python-free `NativeDescriptorCall` per column for signal.csd_array_multitaper (MNE), signal.coherence_multitaper,
signal.tfr_array_multitaper (MNE), signal.multitaper_jackknife (nitime's jackknife with Thomson's interval) and
signal.covariances (pyriemann.utils.covariance.covariances). The host entry
(signal/host/cross_entry_host.mojo `signal_cross_host_v1`) runs the host column, the device entry
(signal/device/cross_entry_device.mojo `signal_cross_device_v1`) the GPU columns; both decode the request here and run
the same bodies (signal/mt_cross.mojo, signal/csp.mojo) over NEW-SIGNAL's multitaper runners.

THE OPERATION WORD: CROSS_OP_* below (the C path never sets an ADMITTED bit; every refusal runs here).
THE REQUEST (all words borrowed until return): CROSS_ADDRESSES addresses, CROSS_INTS ints, CROSS_FLOATS floats:
  CSD, COHERENCE  a0 X (F32, E x C x T), a1 the result (F32 [F, C, C]: the CSD's real part, or the coherence), a2 the
                  frequencies (F64, F), a3 sizes (I64 [F, K']), a4 the CSD's imaginary part (F32 [F, C, C])
                  i0 E, i1 C, i2 T, i3 low_bias, i4 adaptive, i5 n_fft (-1 None), i6 result capacity, i7 freqs
                  capacity, i8 max_iter;  f0 sfreq, f1 fmin, f2 fmax, f3 bandwidth (-1 None), f4 t0, f5 tmin
                  (-1e308 None), f6 tmax (1e308 None)
  TFR             a0 X (F32, E x C x T), a1 freqs (F64, F), a2 n_cycles (F64, 1 or F), a3 the result (F32: power
                  [E, C, F, T'], avg_power / itc [C, F, T'], avg_power_itc [C, F, T', 2], complex
                  [E, C, M, F, T', 2], phase [E, C, M, F, T'])
                  i0 E, i1 C, i2 T, i3 F, i4 n_cycles count, i5 zero_mean, i6 use_fft, i7 decim, i8 output
                  (mt_cross.mojo TFR_*), i9 result capacity, i10 return_weights;  f0 sfreq, f1 time_bandwidth
  JACKKNIFE       a0 X (F32, S x T), a1 psd, a2 jackknife variance, a3 lower bound, a4 upper bound (F32, S x F each),
                  a5 the frequencies (F64, F), a6 sizes (I64 [F, K'])
                  i0 S, i1 T, i2 low_bias, i3 normalization (0 'length', 1 'full'), i5 capacity (words of each S x F
                  result), i6 freqs capacity;  f0 sfreq, f1 fmin, f2 fmax, f3 bandwidth (-1 None), f4 alpha
  COVARIANCES     a0 X (F32, E x C x T), a1 the result (F32, E x C x C);  i0 E, i1 C, i2 T, i3 estimator
                  (signal/csp.mojo COVS_*, XD_*), i4 capacity
  every operation  a8 the warning bits of the multitaper estimate (signal/multitaper.mojo MT_WARN_*: low_bias kept no taper;
                  the adapters raise MNE's RuntimeWarning from them, signal/spectral_entry.mojo SPECTRAL_WARNING_TEXTS;
                  0: the operation has none), i12 X's dtype word, whose device bit says where it lies
AN X ON THE DEVICE (lane w910; the schema's "device_read") is read where it lies, and an output for which the call packed
address 0 is a field of the RESULT the device entry mints (signal/estimate_lent.mojo).
THE RESULT WORD: that RESULT's handle; 0 for a call whose outputs all had a buffer. A warning of COVARIANCES' estimators
is a notice of the RESULT, minted for it alone where the call has none (`cross_covariances_told`).
Cost: the decode is a handful of word reads once per call; the time window's copy (tmin / tmax) is one parallel copy
of the kept samples; nothing here is in a loop over data."""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from signal.multitaper import mt_plan, MtPlan
from signal.host.mt_host import MtRequest
from signal.spectral_admit import mt_admit
from signal.mt_cross import TFR_COMPLEX, TFR_PHASE, TFR_POWER, TFR_AVG_POWER, TFR_ITC, TFR_AVG_POWER_ITC, TFR_OUTPUTS
from signal.csp import CspTold, csp_covariances_check
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME, MEMBER_NOTICE_CATEGORY_USER
from core.result_array import ResultArray, result_notices_append
from core.robust_covariance_words import mcd_rose_text
from core.member_schema_text import schema_float_fixed
from checks.numerics import identical_mul64

comptime SIGNAL_CROSS_ABI = "mojolearn.signal.cross.v1"
comptime CROSS_OP_CSD = 0
comptime CROSS_OP_COHERENCE = 1
comptime CROSS_OP_TFR = 2
comptime CROSS_OP_JACKKNIFE = 3
comptime CROSS_OP_COVARIANCES = 4
comptime SIGNAL_CROSS_OPERATION_COUNT = 5
#: a7 is the size call's dims (audit-new-csp: SN-SIZE of audit-p3-f6b)
#: a8 the warning bits (lane w910: they were the result word, which is the RESULT's handle now)
comptime SIGNAL_CROSS_ADDRESSES = 9
comptime CROSS_WARN_ADDRESS = 8
#: THE SIZE CALL (audit-p3-f6b SN-SIZE, core/function_call.mojo FUNCTION_SIZE_OPERATION = 1 << 24): operation +
#: CROSS_SIZE_OP asks the entry for the dims only it decides, before any buffer exists; ints and floats only, no
#: element read, no address but a7 (the dims as Int64 words in the json's "dims" order, -1 where unbound)
comptime CROSS_SIZE_OP = 16777216
comptime CROSS_SIZES_ADDRESS = 7
#: i12 X's dtype word (lane w910); no int of the schema is a union's word, which would count from here
comptime SIGNAL_CROSS_INTS = 13
comptime CROSS_DTYPE = 12
comptime SIGNAL_CROSS_FLOATS = 7

#: The operation list a later tool reads to generate adapters (code, public name, the float words' parameters).
comptime SIGNAL_CROSS_OPERATIONS = "0 csd_array_multitaper sfreq;1 coherence_multitaper sfreq;2 tfr_array_multitaper sfreq;3 multitaper_jackknife sfreq;4 covariances -"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct CrossWords(Movable):
    """The request's three spans, read in place."""
    var a: _IntP
    var q: _IntP
    var f: _F64P

    def __init__(out self, aa: Int, pp: Int, ff: Int):
        self.a = _IntP(unsafe_from_address=aa)
        self.q = _IntP(unsafe_from_address=pp)
        self.f = _F64P(unsafe_from_address=ff)


def cross_layout_check(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    if (na != SIGNAL_CROSS_ADDRESSES or np != SIGNAL_CROSS_INTS or nf != SIGNAL_CROSS_FLOATS or not aa or not pp
            or not ff or not result):
        raise Error("RuntimeError: signal cross entry: the request layout differs")
    if operation < 0 or operation >= SIGNAL_CROSS_OPERATION_COUNT:
        raise Error("RuntimeError: unknown signal cross operation " + String(operation))


def cross_size(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int) raises:
    """The size call (module note): multitaper_jackknife's f (dims s, t, f: the kept frequencies, mt_plan's mask,
    no taper designed); tfr_array_multitaper's m (floor(time_bandwidth - 1) tapers) and u (ceil(n_times / |decim|)
    times; dims e, c, t, f, m, u). The refusals the run would raise on these words are raised here first, in its
    words. Once per call; a handful of word reads."""
    if na != SIGNAL_CROSS_ADDRESSES or np != SIGNAL_CROSS_INTS or nf != SIGNAL_CROSS_FLOATS or not aa or not pp or not ff:
        raise Error("RuntimeError: signal cross entry: the size call's layout differs")
    var w = CrossWords(aa, pp, ff)
    var dims = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=w.a[unsafe_offset=CROSS_SIZES_ADDRESS])
    if operation == CROSS_OP_JACKKNIFE:
        mt_admit(w.q[unsafe_offset=0], w.q[unsafe_offset=1], w.f[unsafe_offset=0], 1)
        var plan = mt_plan(w.q[unsafe_offset=1], w.f[unsafe_offset=0], w.f[unsafe_offset=3] > 0.0, w.f[unsafe_offset=3], w.f[unsafe_offset=1], w.f[unsafe_offset=2])
        dims[unsafe_offset=2] = Int64(plan.nf)
    elif operation == CROSS_OP_TFR:
        if w.f[unsafe_offset=1] < 2.0:
            raise Error("ValueError: time_bandwidth should be >= 2.0 for good tapers")
        if w.q[unsafe_offset=7] == 0:
            raise Error("ValueError: slice step cannot be zero")
        dims[unsafe_offset=4] = Int64(Int(w.f[unsafe_offset=1] - 1.0))
        dims[unsafe_offset=5] = Int64(tfr_times_out(w.q[unsafe_offset=2], w.q[unsafe_offset=7]))
    else:
        raise Error("RuntimeError: signal cross entry: operation " + String(operation) + " has no size call")


def _need(capacity: Int, words: Int, what: String) raises:
    if capacity < words:
        raise Error("RuntimeError: signal cross entry: " + what + " needs " + String(words) + " words, the buffer "
                    + "holds " + String(capacity))


struct CrossCall(Movable):
    """A decided call (every operation's words; the unused ones keep their defaults)."""
    var op: Int
    var x: Int
    var epochs: Int
    var channels: Int
    var n_times: Int
    var first: Int
    var sfreq: Float64
    var low_bias: Bool
    var plan: MtPlan
    var out: Int
    #: the CSD's imaginary part (its real part at `out`)
    var out_im: Int
    var out2: Int
    var out3: Int
    var out4: Int
    var freqs_out: Int
    var sizes: Int
    #: where the warning bits go (0: nowhere)
    var warn_at: Int
    #: lane w910, the device column alone: bit 0, X lies on the device; bits 1 to 4, `out`, `out_im` / `out2`, `out3` and
    #: `out4` stay there
    var there: Int
    var freqs: List[Float64]
    var n_cycles: List[Float64]
    var time_bandwidth: Float64
    var zero_mean: Bool
    var use_fft: Bool
    var decim: Int
    var output: Int
    var full: Bool
    var alpha: Float64
    var estimator: Int
    var capacity: Int
    #: the record's full time count (the window's stride)
    var record_times: Int
    #: csd_array_multitaper's adaptive weights and their iteration cap
    var adaptive: Bool
    var max_iter: Int

    def __init__(out self):
        self.adaptive = False
        self.max_iter = 250
        self.op = 0
        self.x = 0
        self.epochs = 0
        self.channels = 0
        self.n_times = 0
        self.record_times = 0
        self.first = 0
        self.sfreq = 1.0
        self.low_bias = True
        self.plan = MtPlan()
        self.out = 0
        self.out_im = 0
        self.out2 = 0
        self.out3 = 0
        self.out4 = 0
        self.freqs_out = 0
        self.sizes = 0
        self.warn_at = 0
        self.there = 0
        self.freqs = List[Float64]()
        self.n_cycles = List[Float64]()
        self.time_bandwidth = 4.0
        self.zero_mean = True
        self.use_fft = True
        self.decim = 1
        self.output = TFR_POWER
        self.full = False
        self.alpha = 0.05
        self.estimator = 1
        self.capacity = 0


def _time_window(n_times: Int, sfreq: Float64, t0: Float64, has_tmin: Bool, tmin_in: Float64, has_tmax: Bool,
                 tmax_in: Float64, fmin: Float64, fmax: Float64) raises -> Tuple[Int, Int]:
    """MNE `_prepare_csd_array` (its refusals, in its order) and csd_array_multitaper's window: times =
    np.arange(n_times) * tstep + t0 (tstep = 1 / sfreq), tstart = searchsorted(times, tmin - 1e-10), tstop =
    searchsorted(times, tmax + 1e-10): the first kept sample and the count. AUDIT FIX (audit-new-csp): was mne's
    `_time_mask` (rounded to the sample grid, a different rule and refusal) and missed `_prepare_csd_array`'s four
    refusals."""
    var tstep = 1.0 / sfreq
    # w95-census-c (2026-12-14): the time grid's products pinned, numpy's two roundings (census sites
    # signal_cross_host_v1 / signal_cross_device_v1 2/0)
    var last = identical_mul64(Float64(n_times - 1), tstep) + t0
    var tmax = tmax_in if has_tmax else last
    var tmin = tmin_in if has_tmin else t0
    if tmax <= tmin:
        raise Error("ValueError: tmax must be larger than tmin")
    if tmin < t0 - tstep:
        raise Error("ValueError: tmin should be larger than the smallest data time point")
    if tmax > last + tstep:
        raise Error("ValueError: tmax should be smaller than the largest data time point")
    if fmax <= fmin:
        raise Error("ValueError: fmax must be larger than fmin")
    var first = 0
    var stop = 0
    for i in range(n_times):  # small-loop(the time grid, once per call: the window of the structure, no data)
        var ti = identical_mul64(Float64(i), tstep) + t0
        if ti < tmin - 1e-10:
            first = i + 1
        if ti < tmax + 1e-10:
            stop = i + 1
    var count = stop - first
    if count < 1:
        raise Error("ValueError: csd_array_multitaper: no time sample lies between tmin=" + String(tmin) + " and tmax="
                    + String(tmax))
    return (first, count)


def cross_csd_decode(operation: Int, w: CrossWords) raises -> CrossCall:
    """csd_array_multitaper(X, sfreq, t0=0, fmin=0, fmax=inf, tmin=None, tmax=None, ch_names=None, n_fft=None,
    bandwidth=None, adaptive=False, low_bias=True, projs=None, n_jobs=None, *, max_iter=250, verbose=None) and the
    coherence over it: MNE's refusals, the time window, the plan (psd_array_multitaper's, with the frequencies above
    0 Hz: MNE's CSD drops the DC word)."""
    var c = CrossCall()
    c.op = operation
    c.x = w.a[unsafe_offset=0]
    c.epochs = w.q[unsafe_offset=0]
    c.channels = w.q[unsafe_offset=1]
    var n_all = w.q[unsafe_offset=2]
    c.sfreq = w.f[unsafe_offset=0]
    mt_admit(c.epochs * c.channels, n_all, c.sfreq, w.q[unsafe_offset=8])
    # adaptive=True (AUDIT, audit-new-csp: was refused for want of the runners' spectra stage, now there): MNE
    # `_csd_multitaper` weighs each (epoch, channel) signal's tapers by its own adaptive d_k (the runner's dk)
    c.adaptive = w.q[unsafe_offset=4] != 0
    c.max_iter = w.q[unsafe_offset=8]
    # tmin / tmax None are the schema's sentinels -1e308 / 1e308 (a float word cannot say None)
    var window = _time_window(n_all, c.sfreq, w.f[unsafe_offset=4], w.f[unsafe_offset=5] > -1.0e307, w.f[unsafe_offset=5], w.f[unsafe_offset=6] < 1.0e307, w.f[unsafe_offset=6], w.f[unsafe_offset=1],
                              w.f[unsafe_offset=2])
    c.record_times = n_all
    c.first = window[0]
    c.n_times = window[1]
    # n_fft (AUDIT, audit-new-csp: was refused unless equal to the window): None is the window's length; numpy's
    # rfft(x, n) crops or zero-pads, and refuses n < 1 in its own words
    var n_fft = c.n_times if w.q[unsafe_offset=5] == -1 else w.q[unsafe_offset=5]
    if n_fft < 1:
        raise Error("ValueError: Invalid number of FFT data points (" + String(n_fft) + ") specified.")
    var fmin = w.f[unsafe_offset=1]
    if not (fmin > 0.0):
        fmin = 5e-324  # the smallest positive double: f > 0 and f >= fmin
    # bandwidth None is the schema's -1.0 (MNE refuses a bandwidth that is not positive through mt_plan's words)
    c.plan = mt_plan(c.n_times, c.sfreq, w.f[unsafe_offset=3] > 0.0, w.f[unsafe_offset=3], fmin, w.f[unsafe_offset=2], n_fft)
    if c.plan.nf == 0:
        raise Error("ValueError: No discrete fourier transform results within the given frequency window. Please "
                    + "widen either the frequency window or the time window")
    c.low_bias = w.q[unsafe_offset=3] != 0
    c.out = w.a[unsafe_offset=1]
    c.out_im = w.a[unsafe_offset=4] if operation == CROSS_OP_CSD else 0
    c.freqs_out = w.a[unsafe_offset=2]
    c.sizes = w.a[unsafe_offset=3]
    c.warn_at = w.a[unsafe_offset=CROSS_WARN_ADDRESS]
    var words = c.plan.nf * c.channels * c.channels
    _need(w.q[unsafe_offset=6], words, "the result")
    if operation == CROSS_OP_CSD and c.out_im == 0 and c.out != 0:
        raise Error("RuntimeError: signal cross entry: the CSD's imaginary part needs its buffer (address 4)")
    _need(w.q[unsafe_offset=7], c.plan.nf, "freqs")
    _freqs_out(c)
    return c^


def _freqs_out(c: CrossCall):
    """The kept frequencies into the call's buffer for them (none: an X on the device; signal/estimate_lent.mojo `values`)."""
    if c.freqs_out == 0:
        return
    var fd = _F64P(unsafe_from_address=c.freqs_out)
    for i in range(c.plan.nf):  # small-loop(the kept frequencies, once per call)
        fd[unsafe_offset=i] = c.plan.freqs[i]


def cross_window(c: CrossCall, mut held: List[Float32]) raises -> Int:
    """The address of the window's samples as S x T' contiguous float32 words: X itself when the window is the whole
    record, else `held`, a copy of each signal's kept run (one parallel copy, signals across the host cores; the
    caller keeps `held` alive through the run)."""
    if c.first == 0 and c.n_times == c.record_times:
        return c.x
    var signals = c.epochs * c.channels
    var t = c.n_times
    held = List[Float32](length=max(signals * t, 1), fill=Float32(0))
    var hp = held.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var xp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=c.x)
    var stride = c.record_times
    var first = c.first

    def task(s: Int) {imm hp, imm xp, imm t, imm stride, imm first}:
        unsafe_memcpy(dest=hp.unsafe_offset(s * t), src=xp.unsafe_offset(s * stride).unsafe_offset(first), count=t)

    host_parallelize(task, signals, signals * (t + 16))  # a word moved a sample
    return Int(held.unsafe_ptr())


def cross_tfr_decode(w: CrossWords) raises -> CrossCall:
    """tfr_array_multitaper(data, sfreq, freqs, n_cycles=7.0, zero_mean=True, time_bandwidth=4.0, use_fft=True,
    decim=1, output='complex', n_jobs=None, *, return_weights=False, verbose=None): the decode; the wavelets'
    refusals are `tfr_wavelets`' (signal/mt_cross.mojo), in MNE's order."""
    var c = CrossCall()
    c.op = CROSS_OP_TFR
    c.x = w.a[unsafe_offset=0]
    c.epochs = w.q[unsafe_offset=0]
    c.channels = w.q[unsafe_offset=1]
    c.n_times = w.q[unsafe_offset=2]
    c.record_times = c.n_times
    c.sfreq = w.f[unsafe_offset=0]
    if c.n_times < 1:
        raise Error("ValueError: tfr_array_multitaper: data must have at least one time sample")
    if not (c.sfreq > 0.0):
        raise Error("ValueError: tfr_array_multitaper: sfreq must be positive, got " + String(c.sfreq))
    var nf = w.q[unsafe_offset=3]
    var fp = _F64P(unsafe_from_address=w.a[unsafe_offset=1])
    for i in range(nf):  # small-loop(the frequencies, once per call)
        c.freqs.append(fp[unsafe_offset=i])
    var ncp = _F64P(unsafe_from_address=w.a[unsafe_offset=2])
    for i in range(w.q[unsafe_offset=4]):  # small-loop(the cycle counts, once per call)
        c.n_cycles.append(ncp[unsafe_offset=i])
    c.zero_mean = w.q[unsafe_offset=5] != 0
    c.use_fft = w.q[unsafe_offset=6] != 0
    # MNE `_check_tfr_param`: n_cycles one number or one per frequency (its words; `_make_dpss` repeats the test
    # later with other words that this one makes unreachable)
    if len(c.n_cycles) != 1 and len(c.n_cycles) != nf:
        raise Error("ValueError: n_cycles must be a float or an array of length " + String(nf) + " frequencies, got "
                    + String(len(c.n_cycles)) + " cycles instead.")
    # decim: MNE's `_ensure_slice(decim)` = slice(None, None, decim): every decim-th time from the first, or (a
    # negative step) from the last backwards; numpy refuses a zero step (AUDIT, audit-new-csp: decim > 1 was refused
    # for want of sizing; its time count is known from the arguments, a DIM of the size call)
    c.decim = w.q[unsafe_offset=7]
    if c.decim == 0:
        raise Error("ValueError: slice step cannot be zero")
    c.output = w.q[unsafe_offset=8]
    if c.output < 0 or c.output >= TFR_OUTPUTS:
        raise Error("RuntimeError: tfr_array_multitaper: unknown output code " + String(c.output))
    c.time_bandwidth = w.f[unsafe_offset=1]
    # MNE `_compute_tfr`: the Nyquist test after the parameters' (its words, one decimal as Python's :0.1f)
    var top = 0.0
    for i in range(nf):  # small-loop(the frequencies, once per call)
        if c.freqs[i] > top:
            top = c.freqs[i]
    for i in range(nf):  # small-loop(the frequencies, once per call)
        if c.freqs[i] > c.sfreq / 2.0:
            raise Error("ValueError: Cannot compute freq above Nyquist freq of the data ("
                        + schema_float_fixed(c.sfreq / 2.0, 1) + " Hz), got " + schema_float_fixed(top, 1) + " Hz")
    c.out = w.a[unsafe_offset=3]
    c.capacity = w.q[unsafe_offset=9]
    return c^


def tfr_times_out(n_times: Int, decim: Int) -> Int:
    """len(range(n_times)[::decim]) for a nonzero step: ceil(n_times / |decim|)."""
    var step = decim if decim > 0 else -decim
    return (n_times + step - 1) // step


@always_inline
def tfr_time_index(to: Int, n_times: Int, decim: Int) -> Int:
    """The input time of output time `to` under slice(None, None, decim): to decim from the first sample, or
    n_times - 1 + to decim (decim < 0) from the last."""
    return to * decim if decim > 0 else n_times - 1 + to * decim


def tfr_result_words(c: CrossCall, tapers: Int) -> Int:
    var tout = tfr_times_out(c.n_times, c.decim)
    var nf = len(c.freqs)
    if c.output == TFR_POWER:
        return c.epochs * c.channels * nf * tout
    if c.output == TFR_AVG_POWER or c.output == TFR_ITC:
        return c.channels * nf * tout
    if c.output == TFR_AVG_POWER_ITC:
        return 2 * c.channels * nf * tout
    if c.output == TFR_COMPLEX:
        return 2 * c.epochs * c.channels * tapers * nf * tout
    return c.epochs * c.channels * tapers * nf * tout


def tfr_result_elements(c: CrossCall, tapers: Int) -> Int:
    """The result's ELEMENTS (a complex64 element is one (re, im) pair: the capacity word counts elements, as
    core/function_call.mojo sizes every dtype)."""
    var words = tfr_result_words(c, tapers)
    if c.output == TFR_COMPLEX or c.output == TFR_AVG_POWER_ITC:
        return words // 2
    return words


def cross_jackknife_decode(w: CrossWords) raises -> CrossCall:
    """multitaper_jackknife(x, sfreq, fmin=0.0, fmax=inf, bandwidth=None, low_bias=True, normalization='length',
    alpha=0.05): psd_array_multitaper's refusals and plan, alpha in (0, 1), at least two kept tapers (checked by the
    runner, which knows them)."""
    var c = CrossCall()
    c.op = CROSS_OP_JACKKNIFE
    c.x = w.a[unsafe_offset=0]
    c.epochs = w.q[unsafe_offset=0]  # the signals
    c.channels = 1
    c.n_times = w.q[unsafe_offset=1]
    c.record_times = c.n_times
    c.sfreq = w.f[unsafe_offset=0]
    mt_admit(c.epochs, c.n_times, c.sfreq, 1)
    c.alpha = w.f[unsafe_offset=4]
    if not (c.alpha > 0.0 and c.alpha < 1.0):
        raise Error("ValueError: multitaper_jackknife: alpha must be in (0, 1), got " + String(c.alpha))
    c.plan = mt_plan(c.n_times, c.sfreq, w.f[unsafe_offset=3] > 0.0, w.f[unsafe_offset=3], w.f[unsafe_offset=1], w.f[unsafe_offset=2])
    c.low_bias = w.q[unsafe_offset=2] != 0
    c.full = w.q[unsafe_offset=3] == 1
    c.out = w.a[unsafe_offset=1]
    c.out2 = w.a[unsafe_offset=2]
    c.out3 = w.a[unsafe_offset=3]
    c.out4 = w.a[unsafe_offset=4]
    c.freqs_out = w.a[unsafe_offset=5]
    c.sizes = w.a[unsafe_offset=6]
    c.warn_at = w.a[unsafe_offset=CROSS_WARN_ADDRESS]
    _need(w.q[unsafe_offset=5], c.epochs * c.plan.nf, "each result")
    _need(w.q[unsafe_offset=6], c.plan.nf, "freqs")
    _freqs_out(c)
    return c^


def cross_covariances_decode(w: CrossWords) raises -> CrossCall:
    """covariances(X, estimator='cov'): the shape (pyriemann's check: X of three axes, here epochs x channels x
    times) and the estimator code (the schema's enum refused every other name in pyriemann's words)."""
    var c = CrossCall()
    c.op = CROSS_OP_COVARIANCES
    c.x = w.a[unsafe_offset=0]
    c.epochs = w.q[unsafe_offset=0]
    c.channels = w.q[unsafe_offset=1]
    c.n_times = w.q[unsafe_offset=2]
    c.estimator = w.q[unsafe_offset=3]
    csp_covariances_check(c.estimator)
    if c.epochs < 1 or c.channels < 1 or c.n_times < 1:
        raise Error("ValueError: covariances: X must be epochs x channels x times with at least one of each")
    c.out = w.a[unsafe_offset=1]
    _need(w.q[unsafe_offset=4], c.epochs * c.channels * c.channels, "the result")
    return c^


def cross_covariances_told(told: CspTold, mut fields: List[ResultArray]):
    """What covariances' estimators said of the call, as the notices of its RESULT: pyriemann's "Convergence not reached"
    of an M-estimator, once for all the epochs it happened in, and the determinant search's warning. No field for a call
    with nothing to say."""
    var texts = List[String]()
    var categories = List[Int]()
    if told.cut > 0:
        texts.append(String("Convergence not reached"))
        categories.append(MEMBER_NOTICE_CATEGORY_USER)
    if told.rose > 0:
        texts.append(mcd_rose_text(told.rose))
        categories.append(MEMBER_NOTICE_CATEGORY_RUNTIME)
    result_notices_append(fields, texts, categories)


def cross_mt_request(c: CrossCall, x: Int, signals: Int, output: Int, full: Bool, y: Int, weights: Int) -> MtRequest:
    """psd_array_multitaper's request over the call's plan (remove_dc, fixed weights), for NEW-SIGNAL's runners
    (`mt_run_host`, `mt_run_device`): output 'power' (the PSD itself) or 'complex' (the tapered spectra, 'length'
    normalization) into y; the weights sqrt(lambda) (float64) into `weights`."""
    var r = MtRequest()
    r.there = c.there & 1
    r.x = x
    r.signals = signals
    r.n_times = c.n_times
    r.half_nbw = c.plan.half_nbw
    r.kmax = c.plan.kmax
    r.low_bias = c.low_bias
    r.remove_dc = True
    r.adaptive = c.adaptive
    r.max_iter = c.max_iter
    r.nfft = c.plan.nfft
    r.output = output
    r.sfreq_div = Float32(c.sfreq) if full else Float32(0)
    r.f_lo = c.plan.f_lo
    r.nf = c.plan.nf
    r.y = y
    r.weights = weights
    return r^


def cross_lambdas(rt: List[Float64], kk: Int, mut lam: List[Float32]) -> Float64:
    """lambda_k = sqrt(lambda_k)^2 from the runner's float64 weights, narrowed once; returns their float64 sum."""
    lam = List[Float32](length=max(kk, 1), fill=Float32(0))
    var s = 0.0
    for k in range(kk):  # small-loop(the kept tapers)
        var l = identical_mul64(rt[k], rt[k])  # w95-census-c: pinned (it feeds the sum below)
        lam[k] = Float32(l)
        s += l
    return s


def cross_finish(c: CrossCall, kk: Int, warn: Int, result: Int):
    """The sizes [F, K'] (when the operation has them), the warning bits where the request has a word for them, and the
    result word: 0, no RESULT."""
    if c.sizes != 0:
        var sizes = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=c.sizes)
        sizes[unsafe_offset=0] = Int64(c.plan.nf)
        sizes[unsafe_offset=1] = Int64(kk)
    if c.warn_at != 0:
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=c.warn_at)[] = Int64(warn)
    _IntP(unsafe_from_address=result)[] = 0
