# SPDX-License-Identifier: Apache-2.0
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
                  (signal/csp.mojo COVS_*), i4 capacity
THE RESULT WORD: the warning bits of the multitaper estimate (signal/multitaper.mojo MT_WARN_*: low_bias kept no
taper; the adapters raise MNE's RuntimeWarning from them, signal/spectral_entry.mojo SPECTRAL_WARNING_TEXTS); 0
otherwise.
Cost: the decode is a handful of word reads once per call; the time window's copy (tmin / tmax) is one parallel copy
of the kept samples; nothing here is in a loop over data."""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from signal.multitaper import mt_plan, MtPlan
from signal.host.mt_host import MtRequest
from signal.spectral_admit import mt_admit
from signal.mt_cross import TFR_COMPLEX, TFR_PHASE, TFR_POWER, TFR_AVG_POWER, TFR_ITC, TFR_AVG_POWER_ITC, TFR_OUTPUTS
from signal.csp import COVS_ESTIMATORS

comptime SIGNAL_CROSS_ABI = "mojolearn.signal.cross.v1"
comptime CROSS_OP_CSD = 0
comptime CROSS_OP_COHERENCE = 1
comptime CROSS_OP_TFR = 2
comptime CROSS_OP_JACKKNIFE = 3
comptime CROSS_OP_COVARIANCES = 4
comptime SIGNAL_CROSS_OPERATION_COUNT = 5
comptime SIGNAL_CROSS_ADDRESSES = 7
comptime SIGNAL_CROSS_INTS = 12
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


def _need(capacity: Int, words: Int, what: String) raises:
    if capacity < words:
        raise Error("RuntimeError: signal cross entry: " + what + " needs " + String(words) + " words, the buffer "
                    + "holds " + String(capacity))


def _round_half_even(v: Float64) -> Int:
    """Python's round() of a float to an int (ties to even)."""
    var lo = Int(v) if v >= 0.0 or Float64(Int(v)) == v else Int(v) - 1
    var frac = v - Float64(lo)
    if frac > 0.5:
        return lo + 1
    if frac < 0.5:
        return lo
    return lo if lo % 2 == 0 else lo + 1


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
    var freqs: List[Float64]
    var n_cycles: List[Float64]
    var time_bandwidth: Float64
    var zero_mean: Bool
    var decim: Int
    var output: Int
    var full: Bool
    var alpha: Float64
    var estimator: Int
    var capacity: Int
    #: the record's full time count (the window's stride)
    var record_times: Int

    def __init__(out self):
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
        self.freqs = List[Float64]()
        self.n_cycles = List[Float64]()
        self.time_bandwidth = 4.0
        self.zero_mean = True
        self.decim = 1
        self.output = TFR_POWER
        self.full = False
        self.alpha = 0.05
        self.estimator = 1
        self.capacity = 0


def _time_window(n_times: Int, sfreq: Float64, t0: Float64, has_tmin: Bool, tmin_in: Float64, has_tmax: Bool,
                 tmax_in: Float64) raises -> Tuple[Int, Int]:
    """MNE `_time_mask(times, tmin, tmax, sfreq)` over times = t0 + arange(n) / sfreq: the first kept sample and the
    count (a contiguous run)."""
    var tmin = tmin_in if has_tmin else t0
    var tmax = tmax_in if has_tmax else t0 + Float64(n_times - 1) / sfreq
    var lo = Float64(_round_half_even(tmin * sfreq)) / sfreq - 0.5 / sfreq
    var hi = Float64(_round_half_even(tmax * sfreq)) / sfreq + 0.5 / sfreq
    var first = -1
    var count = 0
    for i in range(n_times):  # small-loop(the time grid, once per call: a mask of the structure, no data)
        var ti = t0 + Float64(i) / sfreq
        if ti >= lo and ti <= hi:
            if first < 0:
                first = i
            count += 1
    if count == 0:
        raise Error("ValueError: No samples remain when using tmin=" + String(tmin) + " and tmax=" + String(tmax)
                    + " (original time bounds are [" + String(t0) + ", " + String(t0 + Float64(n_times - 1) / sfreq)
                    + "])")
    return (first, count)


def cross_csd_decode(operation: Int, w: CrossWords) raises -> CrossCall:
    """csd_array_multitaper(X, sfreq, t0=0, fmin=0, fmax=inf, tmin=None, tmax=None, ch_names=None, n_fft=None,
    bandwidth=None, adaptive=False, low_bias=True, projs=None, n_jobs=None, *, max_iter=250, verbose=None) and the
    coherence over it: MNE's refusals, the time window, the plan (psd_array_multitaper's, with the frequencies above
    0 Hz: MNE's CSD drops the DC word)."""
    var c = CrossCall()
    c.op = operation
    c.x = w.a[0]
    c.epochs = w.q[0]
    c.channels = w.q[1]
    var n_all = w.q[2]
    c.sfreq = w.f[0]
    mt_admit(c.epochs * c.channels, n_all, c.sfreq, w.q[8])
    if w.q[4] != 0:
        raise Error("NotImplementedError: csd_array_multitaper: adaptive=True is not served yet: the adaptive weights "
                    + "of every (epoch, channel) signal need the multitaper runner's spectra stage "
                    + "(signal/host/mt_host.mojo), which psd_array_multitaper does not hand out; use adaptive=False")
    # tmin / tmax None are the schema's sentinels -1e308 / 1e308 (a float word cannot say None)
    var window = _time_window(n_all, c.sfreq, w.f[4], w.f[5] > -1.0e307, w.f[5], w.f[6] < 1.0e307, w.f[6])
    c.record_times = n_all
    c.first = window[0]
    c.n_times = window[1]
    if w.q[5] >= 0 and w.q[5] != c.n_times:
        raise Error("NotImplementedError: csd_array_multitaper: n_fft=" + String(w.q[5]) + " (a zero-padded "
                    + "transform) is not served yet; leave n_fft=None (the window's " + String(c.n_times)
                    + " samples)")
    var fmin = w.f[1]
    if not (fmin > 0.0):
        fmin = 5e-324  # the smallest positive double: f > 0 and f >= fmin
    # bandwidth None is the schema's -1.0 (MNE refuses a bandwidth that is not positive through mt_plan's words)
    c.plan = mt_plan(c.n_times, c.sfreq, w.f[3] > 0.0, w.f[3], fmin, w.f[2])
    c.low_bias = w.q[3] != 0
    c.out = w.a[1]
    c.out_im = w.a[4] if operation == CROSS_OP_CSD else 0
    c.freqs_out = w.a[2]
    c.sizes = w.a[3]
    var words = c.plan.nf * c.channels * c.channels
    _need(w.q[6], words, "the result")
    if operation == CROSS_OP_CSD and c.out_im == 0:
        raise Error("RuntimeError: signal cross entry: the CSD's imaginary part needs its buffer (address 4)")
    _need(w.q[7], c.plan.nf, "freqs")
    var fd = _F64P(unsafe_from_address=c.freqs_out)
    for i in range(c.plan.nf):  # small-loop(the kept frequencies, once per call)
        fd[i] = c.plan.freqs[i]
    return c^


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
        unsafe_memcpy(dest=hp + s * t, src=xp + s * stride + first, count=t)

    host_parallelize(task, signals)
    return Int(held.unsafe_ptr())


def cross_tfr_decode(w: CrossWords) raises -> CrossCall:
    """tfr_array_multitaper(data, sfreq, freqs, n_cycles=7.0, zero_mean=True, time_bandwidth=4.0, use_fft=True,
    decim=1, output='complex', n_jobs=None, *, return_weights=False, verbose=None): the decode; the wavelets'
    refusals are `tfr_wavelets`' (signal/mt_cross.mojo), in MNE's order."""
    var c = CrossCall()
    c.op = CROSS_OP_TFR
    c.x = w.a[0]
    c.epochs = w.q[0]
    c.channels = w.q[1]
    c.n_times = w.q[2]
    c.record_times = c.n_times
    c.sfreq = w.f[0]
    if c.n_times < 1:
        raise Error("ValueError: tfr_array_multitaper: data must have at least one time sample")
    if not (c.sfreq > 0.0):
        raise Error("ValueError: tfr_array_multitaper: sfreq must be positive, got " + String(c.sfreq))
    var nf = w.q[3]
    var fp = _F64P(unsafe_from_address=w.a[1])
    for i in range(nf):  # small-loop(the frequencies, once per call)
        c.freqs.append(fp[i])
    var ncp = _F64P(unsafe_from_address=w.a[2])
    for i in range(w.q[4]):  # small-loop(the cycle counts, once per call)
        c.n_cycles.append(ncp[i])
    c.zero_mean = w.q[5] != 0
    c.decim = w.q[7]
    if c.decim < 1:
        raise Error("ValueError: decim must be an int >= 1 or a slice, got " + String(c.decim))
    c.output = w.q[8]
    if c.output < 0 or c.output >= TFR_OUTPUTS:
        raise Error("RuntimeError: tfr_array_multitaper: unknown output code " + String(c.output))
    if w.q[10] != 0 and c.output != TFR_COMPLEX and c.output != TFR_PHASE:
        raise Error("ValueError: return_weights=True is only valid for output='complex' or 'phase'")
    if w.q[10] != 0:
        raise Error("NotImplementedError: tfr_array_multitaper: return_weights=True is not served yet (the weights "
                    + "come with output='complex' / 'phase', whose taper axis the C function layout cannot size)")
    c.time_bandwidth = w.f[1]
    c.out = w.a[3]
    c.capacity = w.q[9]
    return c^


def tfr_times_out(n_times: Int, decim: Int) -> Int:
    """len(range(0, n_times, decim))."""
    return (n_times + decim - 1) // decim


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


def cross_jackknife_decode(w: CrossWords) raises -> CrossCall:
    """multitaper_jackknife(x, sfreq, fmin=0.0, fmax=inf, bandwidth=None, low_bias=True, normalization='length',
    alpha=0.05): psd_array_multitaper's refusals and plan, alpha in (0, 1), at least two kept tapers (checked by the
    runner, which knows them)."""
    var c = CrossCall()
    c.op = CROSS_OP_JACKKNIFE
    c.x = w.a[0]
    c.epochs = w.q[0]  # the signals
    c.channels = 1
    c.n_times = w.q[1]
    c.record_times = c.n_times
    c.sfreq = w.f[0]
    mt_admit(c.epochs, c.n_times, c.sfreq, 1)
    c.alpha = w.f[4]
    if not (c.alpha > 0.0 and c.alpha < 1.0):
        raise Error("ValueError: multitaper_jackknife: alpha must be in (0, 1), got " + String(c.alpha))
    c.plan = mt_plan(c.n_times, c.sfreq, w.f[3] > 0.0, w.f[3], w.f[1], w.f[2])
    c.low_bias = w.q[2] != 0
    c.full = w.q[3] == 1
    c.out = w.a[1]
    c.out2 = w.a[2]
    c.out3 = w.a[3]
    c.out4 = w.a[4]
    c.freqs_out = w.a[5]
    c.sizes = w.a[6]
    _need(w.q[5], c.epochs * c.plan.nf, "each result")
    _need(w.q[6], c.plan.nf, "freqs")
    var fd = _F64P(unsafe_from_address=c.freqs_out)
    for i in range(c.plan.nf):  # small-loop(the kept frequencies, once per call)
        fd[i] = c.plan.freqs[i]
    return c^


def cross_covariances_decode(w: CrossWords) raises -> CrossCall:
    """covariances(X, estimator='cov'): the shape (pyriemann's check: X of three axes, here epochs x channels x
    times) and the estimator code (the schema's enum refused every other name in pyriemann's words)."""
    var c = CrossCall()
    c.op = CROSS_OP_COVARIANCES
    c.x = w.a[0]
    c.epochs = w.q[0]
    c.channels = w.q[1]
    c.n_times = w.q[2]
    c.estimator = w.q[3]
    if c.estimator < 0 or c.estimator >= COVS_ESTIMATORS:
        raise Error("RuntimeError: covariances: unknown estimator code " + String(c.estimator))
    if c.epochs < 1 or c.channels < 1 or c.n_times < 1:
        raise Error("ValueError: covariances: X must be epochs x channels x times with at least one of each")
    c.out = w.a[1]
    _need(w.q[4], c.epochs * c.channels * c.channels, "the result")
    return c^


def cross_mt_request(c: CrossCall, x: Int, signals: Int, output: Int, full: Bool, y: Int, weights: Int) -> MtRequest:
    """psd_array_multitaper's request over the call's plan (remove_dc, fixed weights), for NEW-SIGNAL's runners
    (`mt_run_host`, `mt_run_device`): output 'power' (the PSD itself) or 'complex' (the tapered spectra, 'length'
    normalization) into y; the weights sqrt(lambda) (float64) into `weights`."""
    var r = MtRequest()
    r.x = x
    r.signals = signals
    r.n_times = c.n_times
    r.half_nbw = c.plan.half_nbw
    r.kmax = c.plan.kmax
    r.low_bias = c.low_bias
    r.remove_dc = True
    r.adaptive = False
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
        var l = rt[k] * rt[k]
        lam[k] = Float32(l)
        s += l
    return s


def cross_finish(c: CrossCall, kk: Int, warn: Int, result: Int):
    """The sizes [F, K'] (when the operation has them) and the warning bits (the result word)."""
    if c.sizes != 0:
        var sizes = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=c.sizes)
        sizes[0] = Int64(c.plan.nf)
        sizes[1] = Int64(kk)
    _IntP(unsafe_from_address=result)[] = warn
