# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal family's native checks (lane nf-signal, 2026-12-01), against closed forms and invariants derived here;
no oracle library. Each `check_*` raises on the first failure; `run_checks()` runs them all. The TestSuite wrapper is
signal/checks/signal_check.mojo (one test per check), which the integrator places beside the other native checks.

On the GPU build every filter also runs through the device column and its words must equal the host column's.

    sinpi64 / cospi64: exact at the quarter points, within 2e-16 of the float64 sine elsewhere
    I0: I0(0) = 1, I0(1), I0(5) to 1e-15 relative
    windows: hann, bartlett, triang closed forms; every family symmetric; periodic = symmetric of M + 1 cropped
    firwin: unit DC gain (sum h = 1), symmetric taps; a highpass has zero DC gain
    butter: N = 1, Wn = 0.5 is b = [0.5, 0.5], a = [1, 0]; |H(pi Wn)|^2 = 1/2 for N = 2..7 (low, high, both band
        edges); unit DC gain; the sos form's response equals the ba form's
    cheby1: |H(pi Wn)|^2 = 1 / (1 + eps^2); cheby2: |H(pi Wn)|^2 = 10^(-rs / 10)
    lfilter: the impulse response of 1 / (1 - z^-1 / 2) is 2^-k exactly; the FIR form within float32 rounding of a
        float64 convolution; filtering in two chunks (zf -> zi) equals filtering the whole, BIT FOR BIT (FIR, DF2T,
        sos); one sos section equals lfilter with its b, a bit for bit; lfilter_zi gives the steady state of a step
    filtfilt / sosfiltfilt: a constant through a unit-DC-gain lowpass stays that constant
    upfirdn: zero insertion (up 2, h = [1]), sample-and-hold (h = [1, 1]), decimation (down 2) exactly; scipy's
        output lengths
    resample_poly's FIR: a constant resampled 3/2 stays that constant in the interior
    welch / periodogram: a cosine on bin 8 of 64 has the periodogram A^2 N / 2 there and ~0 elsewhere; a constant
        (detrend constant) and a ramp (detrend linear) have a zero spectrum; the two-sided spectrum of a real signal
        is the one-sided one undoubled, mirrored
    stft / istft: istft(stft(x)) returns x (hann, 50 % overlap, zero boundary, padded) to float32 rounding;
        csd(x, x) is welch(x) BIT FOR BIT with a zero imaginary part; the spectrogram of a constant (detrend
        constant) is zero
    wavelets: the derived Daubechies filters (db1..db8) sum to sqrt 2, are orthonormal to their even shifts and
        have N vanishing moments; db2 is (1 + sqrt 3, 3 + sqrt 3, 3 - sqrt 3, 1 - sqrt 3) / (4 sqrt 2);
        idwt(dwt(x)) = x for every order and mode; the central frequencies of morl and mexh are pywt's 0.8125, 0.25
    change points: CUSUM of a step is exact; PELT finds the two steps of a noiseless signal; every BOCPD column sums
        to 1; lgamma at 1/2, 1 and 10
"""
from std.math import cos, sin, pow, floor, sqrt
from std.memory import bitcast
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words, assert_close
from signal.sig_math import sinpi64, cospi64, PI64
from core.special_d64 import sd_i0  # lane w530-t1: signal/sig_math.mojo bessel_i0_64 deleted; the one I0 body
from core.d64_words import dw, dv
from signal.windows import (
    WinSpec, WIN_HANN, WIN_BARTLETT, WIN_TRIANG, WIN_BOXCAR, WIN_HAMMING, WIN_BLACKMAN, WIN_NUTTALL,
    WIN_BLACKMANHARRIS, WIN_FLATTOP, WIN_PARZEN, WIN_BOHMAN, WIN_BARTHANN, WIN_COSINE, WIN_KAISER, WIN_GAUSSIAN,
    WIN_GENERAL_GAUSSIAN, WIN_TUKEY, WIN_LANCZOS, WIN_EXPONENTIAL,
)
from signal.design import (
    window_values, Zpk, firwin_design, iir_design, zpk2tf_b, zpk2tf_a, zpk2sos, lfilter_zi_design, sosfilt_zi_design, FT_BUTTER,
    FT_CHEBY1, FT_CHEBY2, BT_LOWPASS, BT_HIGHPASS, BT_BANDPASS, BT_BANDSTOP,
)
from signal.sig_plan import (
    SIG_OP_DESIGN, DS_WINDOW, DS_FIRWIN, DS_IIR, DS_LFILTER_ZI, DS_SOSFILT_ZI,
    sig_program_read, SIG_WORDS, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT,
    SIG_OP_UPFIRDN, SIG_OP_WELCH, SIG_OP_STFT, SIG_OP_CSD, SIG_OP_ISTFT, SIG_STFT_COMPLEX, SIG_STFT_PSD,
)
from signal.sig_body import SIG_DETREND_NONE, SIG_DETREND_CONSTANT, SIG_DETREND_LINEAR
from core.signal_lengths import PAD_ODD, PAD_ZEROS, PAD_NONE
from signal.host.sig_host import sig_run_host
from signal.table_windows import TW_KAISER_DERIVED, table_window
from signal.dft64 import wavelet_central
from core.signal_lengths import wavelet_order, WAVE_BIOR, WAVE_RBIO
from signal.wavelets import WaveletFilters, daubechies_rec_lo, CwtTables, CWT_MORL, CWT_MEXH, CWT_PRECISION
from signal.changepoint import lgamma64, pelt_run, bocpd_run
from signal.sig_plan import SIG_OP_DWT, SIG_OP_IDWT, SIG_OP_CUSUM
from core.signal_lengths import SIG_EXT_ZERO, SIG_EXT_SYMMETRIC, SIG_EXT_PERIODIC, SIG_EXT_REFLECT, SIG_EXT_ANTISYMMETRIC
from signal.sig_math import sqrt64
from signal.device.sig_device import sig_run_device
from signal.design_words import IIR_ZPK, IIR_BA, IIR_SOS, iir_out_words
from signal.window_units import WS_DENSITY, WindowAsk, frequency_axis, segment_axis


def _close64(got: Float64, want: Float64, tol: Float64, what: String) raises:
    require(abs(got - want) <= tol, what + ": got " + String(got) + ", want " + String(want))


def _spec(code: Int) -> WinSpec:
    return WinSpec(code, Float64(0), Float64(0), 0, False)


# ---------------------------------------------------------------- RUN through the columns


struct _Call(Movable):
    """One filter program: its words and the buffers they name (kept alive for the run)."""

    var words: List[Int64]
    var x: List[Float32]
    var b: List[Float32]
    var a: List[Float32]
    var c: List[Float32]
    var zi: List[Float32]

    def __init__(out self, op: Int, var x: List[Float32], var b: List[Float32], var a: List[Float32], lines: Int,
                 n: Int, n_out: Int, nc: Int):
        self.x = x^
        self.b = b^
        self.a = a^
        self.c = List[Float32]()
        self.zi = List[Float32]()
        self.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
        self.words[0] = Int64(op)
        self.words[1] = Int64(Int(self.x.unsafe_ptr()))
        self.words[3] = Int64(Int(self.b.unsafe_ptr()))
        self.words[4] = Int64(Int(self.a.unsafe_ptr())) if len(self.a) > 0 else Int64(0)
        self.words[7] = Int64(lines)
        self.words[8] = Int64(1)
        self.words[9] = Int64(n)
        self.words[10] = Int64(n_out)
        self.words[11] = Int64(nc)

    def set_c(mut self, var c: List[Float32]):
        self.c = c^
        self.words[16] = Int64(Int(self.c.unsafe_ptr()))

    def set_zi(mut self, var zi: List[Float32]):
        self.zi = zi^
        self.words[5] = Int64(Int(self.zi.unsafe_ptr()))


def _run(mut call: _Call, out_words: Int, zf_words: Int, mut zf: List[Float32]) raises -> List[Float32]:
    """The program through this binary's column; on the GPU build also through the host column, words compared."""
    var y = List[Float32](length=out_words, fill=Float32(-7))
    zf = List[Float32](length=max(zf_words, 1), fill=Float32(-7))
    call.words[2] = Int64(Int(y.unsafe_ptr()))
    call.words[6] = Int64(Int(zf.unsafe_ptr())) if zf_words > 0 else Int64(0)
    var p = sig_program_read(Int(call.words.unsafe_ptr()), len(call.words))
    comptime if CPU_COLUMN_BUILD:
        sig_run_host(p)
    else:
        sig_run_device(p)
        var hy = List[Float32](length=out_words, fill=Float32(-7))
        var hz = List[Float32](length=max(zf_words, 1), fill=Float32(-7))
        call.words[2] = Int64(Int(hy.unsafe_ptr()))
        call.words[6] = Int64(Int(hz.unsafe_ptr())) if zf_words > 0 else Int64(0)
        sig_run_host(sig_program_read(Int(call.words.unsafe_ptr()), len(call.words)))
        assert_same_words[DType.float32](y, hy, "device vs host column, op " + String(Int(call.words[0])))
        if zf_words > 0:
            assert_same_words[DType.float32](zf, hz, "device vs host column final states, op "
                                             + String(Int(call.words[0])))
    return y^


def _f32(v: List[Float64]) -> List[Float32]:
    var out = List[Float32]()
    for i in range(len(v)):
        out.append(Float32(v[i]))
    return out^


def _signal(lines: Int, n: Int, seed: Int) -> List[Float32]:
    """A bounded deterministic signal (a hashed integer stream mapped to [-1, 1), plus a slow sine)."""
    var out = List[Float32]()
    var s = UInt64(seed) * UInt64(0x9E3779B97F4A7C15) + UInt64(1)
    for i in range(lines * n):
        s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var u = Float64(Int(s >> UInt64(40))) / Float64(1 << 24)
        out.append(Float32(u * 2.0 - 1.0 + 0.5 * sin(Float64(i % n) * 0.1)))
    return out^


def _response(b: List[Float64], a: List[Float64], w: Float64) -> Float64:
    """|H(e^{i w})|^2 of b / a in float64 (the check's own evaluation, std cos / sin)."""
    var br = Float64(0)
    var bi = Float64(0)
    for k in range(len(b)):
        br += b[k] * cos(Float64(k) * w)
        bi -= b[k] * sin(Float64(k) * w)
    var ar = Float64(0)
    var ai = Float64(0)
    for k in range(len(a)):
        ar += a[k] * cos(Float64(k) * w)
        ai -= a[k] * sin(Float64(k) * w)
    return (br * br + bi * bi) / (ar * ar + ai * ai)


# ---------------------------------------------------------------- the checks


def check_sinpi_cospi() raises:
    require(sinpi64(Float64(0.5)) == Float64(1) and cospi64(Float64(0)) == Float64(1), "sinpi(1/2), cospi(0)")
    require(sinpi64(Float64(1)) == Float64(0) and cospi64(Float64(0.5)) == Float64(0), "sinpi(1), cospi(1/2)")
    require(sinpi64(Float64(-1.5)) == Float64(1) and cospi64(Float64(1)) == Float64(-1), "sinpi(-3/2), cospi(1)")
    for i in range(-200, 201):
        var x = Float64(i) * 0.0371
        # The reference reduces x by whole periods first (exact: x - 2k is representable for |x| < 8): sin(PI64 * x)
        # at |x| ~ 7 carries PI64 * x's own rounding (~2.5e-15), more than the tolerance (cospi64(-7.3829) was off
        # the unreduced reference by 2.3e-15 and within one ulp of the reduced one).
        var r = x - Float64(2) * floor(x * Float64(0.5) + Float64(0.5))
        _close64(sinpi64(x), sin(PI64 * r), 2e-15, "sinpi64(" + String(x) + ")")
        _close64(cospi64(x), cos(PI64 * r), 2e-15, "cospi64(" + String(x) + ")")


def check_bessel_i0() raises:
    require(dv(sd_i0(dw(Float64(0)))) == Float64(1), "I0(0)")
    _close64(dv(sd_i0(dw(Float64(1)))), 1.2660658777520082, 2e-15, "I0(1)")
    _close64(dv(sd_i0(dw(Float64(5)))), 27.239871823604442, 3e-14, "I0(5)")


def check_windows() raises:
    var h = window_values(_spec(WIN_HANN), 5, True)
    var want_h: List[Float64] = [0.0, 0.5, 1.0, 0.5, 0.0]
    for i in range(5):
        _close64(h[i], want_h[i], 1e-15, "hann(5)")
    var hp = window_values(_spec(WIN_HANN), 4, False)
    var want_hp: List[Float64] = [0.0, 0.5, 1.0, 0.5]
    for i in range(4):
        _close64(hp[i], want_hp[i], 1e-15, "hann(4, periodic)")
    var bt = window_values(_spec(WIN_BARTLETT), 5, True)
    var want_bt: List[Float64] = [0.0, 0.5, 1.0, 0.5, 0.0]
    for i in range(5):
        _close64(bt[i], want_bt[i], 1e-15, "bartlett(5)")
    var t4 = window_values(_spec(WIN_TRIANG), 4, True)
    var want_t4: List[Float64] = [0.25, 0.75, 0.75, 0.25]
    for i in range(4):
        _close64(t4[i], want_t4[i], 1e-15, "triang(4)")
    var codes: List[Int] = [WIN_BOXCAR, WIN_TRIANG, WIN_PARZEN, WIN_BOHMAN, WIN_BLACKMAN, WIN_NUTTALL,
                            WIN_BLACKMANHARRIS, WIN_FLATTOP, WIN_BARTLETT, WIN_HANN, WIN_BARTHANN, WIN_HAMMING,
                            WIN_COSINE, WIN_LANCZOS, WIN_TUKEY]
    for c in range(len(codes)):
        for m in range(2, 12):
            var w = window_values(_spec(codes[c]), m, True)
            for i in range(m):
                _close64(w[i], w[m - 1 - i], 1e-14, "window " + String(codes[c]) + " symmetric, M " + String(m))
            var per = window_values(_spec(codes[c]), m, False)
            var ext = window_values(_spec(codes[c]), m + 1, True)
            for i in range(m):
                require(per[i] == ext[i], "window " + String(codes[c]) + " periodic is the symmetric M + 1 cropped")
    var k0 = window_values(WinSpec(WIN_KAISER, Float64(0), Float64(0), 1, False), 7, True)
    for i in range(7):
        _close64(k0[i], Float64(1), 1e-15, "kaiser beta 0 is the boxcar")
    var g = window_values(WinSpec(WIN_GAUSSIAN, Float64(2), Float64(0), 1, False), 9, True)
    _close64(g[4], Float64(1), 1e-15, "gaussian centre")
    _close64(g[0], 0.1353352832366127, 1e-15, "gaussian exp(-2)")
    var e = window_values(WinSpec(WIN_EXPONENTIAL, Float64(0), Float64(2), 2, True), 5, True)
    _close64(e[0], 0.36787944117144233, 1e-15, "exponential exp(-1)")
    var gg = window_values(WinSpec(WIN_GENERAL_GAUSSIAN, Float64(1), Float64(2), 2, False), 9, True)
    _close64(gg[0], g[0], 1e-15, "general_gaussian p = 1 is the gaussian")
    # a Kaiser window of beta 0 is ones, so point i of the derived one is sqrt((i + 1) / 601), over three runs of points
    var zero: List[Float64] = [0.0]
    var kd = table_window[False](TW_KAISER_DERIVED, 1200, True, zero)
    for i in range(600):
        _close64(kd[i], sqrt(Float64(i + 1) / Float64(601)), 1e-14, "kaiser_bessel_derived beta 0")
        require(kd[1199 - i] == kd[i], "kaiser_bessel_derived is symmetric")


def check_firwin() raises:
    var cut: List[Float64] = [0.3]
    var h = firwin_design(31, cut, _spec(WIN_HAMMING), True, True)
    var s = Float64(0)
    for i in range(31):
        s += h[i]
        _close64(h[i], h[30 - i], 1e-15, "firwin symmetric")
    _close64(s, Float64(1), 1e-13, "firwin lowpass DC gain")
    var hp = firwin_design(31, cut, _spec(WIN_HAMMING), False, True)
    var sh = Float64(0)
    for i in range(31):
        sh += hp[i]
    # scipy.signal.firwin(31, 0.3, pass_zero=False): the windowed band sums do not cancel at DC; scaled to unit gain
    # at Nyquist the DC gain is -0.0016425422411250833 (float64 closed form of scipy's algorithm), not 0
    _close64(sh, -0.0016425422411250833, 1e-13, "firwin highpass DC gain")
    var raised = False
    try:
        _ = firwin_design(30, cut, _spec(WIN_HAMMING), False, True)
    except:
        raised = True
    require(raised, "firwin refuses an even-length highpass")


def check_butter() raises:
    var wn: List[Float64] = [0.5]
    var f1 = iir_design(1, wn, Float64(0), Float64(0), BT_LOWPASS, False, FT_BUTTER, Float64(0), False)
    var b1 = zpk2tf_b(f1)
    var a1 = zpk2tf_a(f1)
    _close64(b1[0], 0.5, 1e-15, "butter(1, 0.5) b0")
    _close64(b1[1], 0.5, 1e-15, "butter(1, 0.5) b1")
    _close64(a1[0], 1.0, 0.0, "butter(1, 0.5) a0")
    _close64(a1[1], 0.0, 1e-15, "butter(1, 0.5) a1")
    for order in range(2, 8):
        var cuts: List[Float64] = [0.1, 0.3, 0.7]
        for ci in range(3):
            var w: List[Float64] = [cuts[ci]]
            var f = iir_design(order, w, Float64(0), Float64(0), BT_LOWPASS, False, FT_BUTTER, Float64(0), False)
            var b = zpk2tf_b(f)
            var a = zpk2tf_a(f)
            _close64(_response(b, a, PI64 * cuts[ci]), 0.5, 1e-8, "butter low |H(Wn)|^2, N " + String(order))
            _close64(_response(b, a, 0.0), 1.0, 1e-9, "butter low DC gain, N " + String(order))
            var fh = iir_design(order, w, Float64(0), Float64(0), BT_HIGHPASS, False, FT_BUTTER, Float64(0), False)
            _close64(_response(zpk2tf_b(fh), zpk2tf_a(fh), PI64 * cuts[ci]), 0.5, 1e-8, "butter high |H(Wn)|^2")
            # the sos form's response is the ba form's
            var sos = zpk2sos(f)
            var resp = Float64(1)
            for s in range(len(sos) // 6):
                var sb: List[Float64] = [sos[6 * s], sos[6 * s + 1], sos[6 * s + 2]]
                var sa: List[Float64] = [sos[6 * s + 3], sos[6 * s + 4], sos[6 * s + 5]]
                require(sa[0] == Float64(1), "zpk2sos a0 is 1")
                resp *= _response(sb, sa, PI64 * 0.2)
            _close64(resp, _response(b, a, PI64 * 0.2), 1e-9, "sos response = ba response, N " + String(order))
    var band: List[Float64] = [0.2, 0.5]
    var fb = iir_design(3, band, Float64(0), Float64(0), BT_BANDPASS, False, FT_BUTTER, Float64(0), False)
    var bb = zpk2tf_b(fb)
    var ab = zpk2tf_a(fb)
    _close64(_response(bb, ab, PI64 * 0.2), 0.5, 1e-8, "butter bandpass lower edge")
    _close64(_response(bb, ab, PI64 * 0.5), 0.5, 1e-8, "butter bandpass upper edge")
    var fs = iir_design(3, band, Float64(0), Float64(0), BT_BANDSTOP, False, FT_BUTTER, Float64(0), False)
    _close64(_response(zpk2tf_b(fs), zpk2tf_a(fs), PI64 * 0.2), 0.5, 1e-8, "butter bandstop edge")
    _close64(_response(zpk2tf_b(fs), zpk2tf_a(fs), 0.0), 1.0, 1e-9, "butter bandstop DC gain")


def check_cheby() raises:
    var wn: List[Float64] = [0.3]
    var rp = Float64(1)
    var eps2 = (pow(10.0, rp / 10.0)) - 1.0
    for order in range(2, 7):
        var f = iir_design(order, wn, rp, Float64(0), BT_LOWPASS, False, FT_CHEBY1, Float64(0), False)
        _close64(_response(zpk2tf_b(f), zpk2tf_a(f), PI64 * 0.3), 1.0 / (1.0 + eps2), 1e-8,
                 "cheby1 |H(Wn)|^2, N " + String(order))
        var rs = Float64(40)
        var g = iir_design(order, wn, Float64(0), rs, BT_LOWPASS, False, FT_CHEBY2, Float64(0), False)
        _close64(_response(zpk2tf_b(g), zpk2tf_a(g), PI64 * 0.3), pow(10.0, -rs / 10.0), 1e-9,
                 "cheby2 |H(Wn)|^2, N " + String(order))


def check_lfilter() raises:
    # the impulse response of 1 / (1 - z^-1 / 2): exact powers of two
    var imp = List[Float32](length=12, fill=Float32(0))
    imp[0] = Float32(1)
    var one: List[Float32] = [1.0, 0.0]
    var den: List[Float32] = [1.0, -0.5]
    var c1 = _Call(SIG_OP_IIR, imp^, one^, den^, 1, 12, 12, 2)
    var zf = List[Float32]()
    var y = _run(c1, 12, 0, zf)
    for k in range(12):
        require(y[k] == Float32(1.0 / Float64(1 << k)), "impulse response 2^-k at " + String(k))
    # the FIR form within float32 rounding of the float64 convolution
    var n = 64
    var x = _signal(3, n, 11)
    var taps: List[Float32] = [0.25, 0.5, 0.25, -0.125, 0.0625]
    var c2 = _Call(SIG_OP_FIR, x.copy(), taps.copy(), List[Float32](), 3, n, n, 5)
    var yf = _run(c2, 3 * n, 0, zf)
    var want = List[Float32]()
    for l in range(3):
        for t in range(n):
            var acc = Float64(0)
            for k in range(5):
                if t - k >= 0:
                    acc += Float64(taps[k]) * Float64(x[l * n + t - k])
            want.append(Float32(acc))
    assert_close[DType.float32](yf, want, 1e-5, 1e-6, "FIR against the float64 convolution")
    # two chunks (zf -> zi) equal the whole, bit for bit: FIR, DF2T and sos
    _check_chunks(SIG_OP_FIR, taps, List[Float32](), 5)
    var bi: List[Float32] = [0.2, 0.3, 0.1]
    var ai: List[Float32] = [1.0, -0.6, 0.2]
    _check_chunks(SIG_OP_IIR, bi, ai, 3)
    # one sos section equals lfilter with its b, a, bit for bit
    var sec: List[Float32] = [0.2, 0.3, 0.1, 1.0, -0.6, 0.2]
    var c3 = _Call(SIG_OP_SOS, x.copy(), sec^, List[Float32](), 3, n, n, 1)
    var ys = _run(c3, 3 * n, 0, zf)
    var c4 = _Call(SIG_OP_IIR, x.copy(), bi.copy(), ai.copy(), 3, n, n, 3)
    var yi = _run(c4, 3 * n, 0, zf)
    assert_same_words[DType.float32](ys, yi, "one sos section vs lfilter")
    # lfilter_zi: a unit step from the steady state stays at the DC gain
    var bd: List[Float64] = [0.2, 0.3, 0.1]
    var ad: List[Float64] = [1.0, -0.6, 0.2]
    var zi = lfilter_zi_design(bd, ad)
    var step = List[Float32](length=20, fill=Float32(1))
    var c5 = _Call(SIG_OP_IIR, step^, bi.copy(), ai.copy(), 1, 20, 20, 3)
    c5.set_zi(_f32(zi))
    var zf5 = List[Float32]()
    var ystep = _run(c5, 20, 2, zf5)
    var dc = (0.2 + 0.3 + 0.1) / (1.0 - 0.6 + 0.2)
    for t in range(20):
        _close64(Float64(ystep[t]), dc, 2e-6, "steady state of a step at " + String(t))


def _check_chunks(op: Int, b: List[Float32], a: List[Float32], nc: Int) raises:
    var n1 = 23
    var n2 = 41
    var whole = _signal(1, n1 + n2, 29)
    var first = List[Float32]()
    var second = List[Float32]()
    for i in range(n1 + n2):
        if i < n1:
            first.append(whole[i])
        else:
            second.append(whole[i])
    var zf = List[Float32]()
    var cw = _Call(op, whole^, b.copy(), a.copy(), 1, n1 + n2, n1 + n2, nc)
    var yw = _run(cw, n1 + n2, 0, zf)
    var c1 = _Call(op, first^, b.copy(), a.copy(), 1, n1, n1, nc)
    c1.set_zi(List[Float32](length=nc - 1, fill=Float32(0)))
    var zf1 = List[Float32]()
    var y1 = _run(c1, n1, nc - 1, zf1)
    var c2 = _Call(op, second^, b.copy(), a.copy(), 1, n2, n2, nc)
    var carried = List[Float32]()
    for i in range(nc - 1):
        carried.append(zf1[i])
    c2.set_zi(carried^)
    var zf2 = List[Float32]()
    var y2 = _run(c2, n2, nc - 1, zf2)
    var joined = y1.copy()
    for i in range(n2):
        joined.append(y2[i])
    assert_same_words[DType.float32](joined, yw, "two chunks vs the whole, op " + String(op))


def check_filtfilt() raises:
    var wn: List[Float64] = [0.2]
    var f = iir_design(3, wn, Float64(0), Float64(0), BT_LOWPASS, False, FT_BUTTER, Float64(0), False)
    var b = zpk2tf_b(f)
    var a = zpk2tf_a(f)
    var zi = lfilter_zi_design(b, a)
    var n = 50
    var x = List[Float32](length=2 * n, fill=Float32(0.75))
    var c = _Call(SIG_OP_FILTFILT, x^, _f32(b), _f32(a), 2, n, n, len(a))
    c.set_c(_f32(zi))
    c.words[12] = Int64(12)
    c.words[13] = Int64(PAD_ODD)
    var zf = List[Float32]()
    var y = _run(c, 2 * n, 0, zf)
    for i in range(2 * n):
        _close64(Float64(y[i]), 0.75, 2e-5, "filtfilt of a constant at " + String(i))
    var sos = zpk2sos(f)
    var nsec = len(sos) // 6
    var szi = sosfilt_zi_design(sos, nsec)
    var xs = List[Float32](length=n, fill=Float32(-1.5))
    var cs = _Call(SIG_OP_SOSFILTFILT, xs^, _f32(sos), List[Float32](), 1, n, n, nsec)
    cs.set_c(_f32(szi))
    cs.words[12] = Int64(9)
    cs.words[13] = Int64(PAD_ODD)
    var ys = _run(cs, n, 0, zf)
    for i in range(n):
        _close64(Float64(ys[i]), -1.5, 4e-5, "sosfiltfilt of a constant at " + String(i))


def check_upfirdn() raises:
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var h1: List[Float32] = [1.0]
    var zf = List[Float32]()
    # up 2, h = [1]: scipy's output length (_output_len) is (4 - 1) 2 + 1 = 7 (SciPy's docstring: upfirdn([1],
    # [1, 2, 3], 3) is [1, 0, 0, 2, 0, 0, 3]); this case said 8, the pre-1.4 padded-filter length (lane oracle-3)
    var c = _Call(SIG_OP_UPFIRDN, x.copy(), h1.copy(), List[Float32](), 1, 4, 7, 1)
    c.words[12] = Int64(2)
    c.words[13] = Int64(1)
    var y = _run(c, 7, 0, zf)
    var want: List[Float32] = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0]
    assert_same_words[DType.float32](y, want, "zero insertion")
    var h2: List[Float32] = [1.0, 1.0]
    var c2 = _Call(SIG_OP_UPFIRDN, x.copy(), h2^, List[Float32](), 1, 4, 8, 2)
    c2.words[12] = Int64(2)
    c2.words[13] = Int64(1)
    var y2 = _run(c2, 8, 0, zf)
    var want2: List[Float32] = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
    assert_same_words[DType.float32](y2, want2, "sample and hold")
    var c3 = _Call(SIG_OP_UPFIRDN, x.copy(), h1.copy(), List[Float32](), 1, 4, 2, 1)
    c3.words[12] = Int64(1)
    c3.words[13] = Int64(2)
    var y3 = _run(c3, 2, 0, zf)
    var want3: List[Float32] = [1.0, 3.0]
    assert_same_words[DType.float32](y3, want3, "decimation")


def check_resample_poly_dc() raises:
    # resample_poly(ones(60), 3, 2): h = 3 firwin(61, 1/3, kaiser 5); n_pre_pad = 2 - 30 % 2 = 2, r = 16, 90 outputs
    var cut: List[Float64] = [1.0 / 3.0]
    var h = firwin_design(61, cut, WinSpec(WIN_KAISER, Float64(5), Float64(0), 1, False), True, True)
    for i in range(61):
        h[i] = h[i] * 3.0
    var n = 60
    var x = List[Float32](length=n, fill=Float32(1))
    var c = _Call(SIG_OP_UPFIRDN, x^, _f32(h), List[Float32](), 1, n, 90, 61)
    c.words[12] = Int64(3)
    c.words[13] = Int64(2)
    c.words[14] = Int64(16)
    c.words[15] = Int64(2)
    var zf = List[Float32]()
    var y = _run(c, 90, 0, zf)
    for m in range(20, 70):
        _close64(Float64(y[m]), 1.0, 2e-3, "resample_poly of ones, interior sample " + String(m))


def _welch(x: List[Float32], lines: Int, n: Int, win: List[Float32], nseg: Int, step: Int, nfft: Int, detrend: Int,
           onesided: Bool, scale: Float32) raises -> List[Float32]:
    var keep = nfft // 2 + 1 if onesided else nfft
    var c = _Call(SIG_OP_WELCH, x.copy(), win.copy(), List[Float32](), lines, n, keep, nseg)
    c.words[12] = Int64(len(win))
    c.words[13] = Int64(step)
    c.words[14] = Int64(nfft)
    c.words[15] = Int64(detrend)
    c.words[17] = Int64(1 if onesided else 0)
    c.words[18] = Int64(Int(bitcast[DType.uint32](scale)))
    var zf = List[Float32]()
    return _run(c, lines * keep, 0, zf)


def check_welch() raises:
    var n = 64
    var x = List[Float32]()
    for t in range(n):
        x.append(Float32(cos(2.0 * PI64 * 8.0 * Float64(t) / Float64(n))))
    var box = List[Float32](length=n, fill=Float32(1))
    # periodogram, boxcar, density at fs = 1: scale 1 / N; one segment
    var p = _welch(x, 1, n, box, 1, n, n, SIG_DETREND_CONSTANT, True, Float32(1.0 / Float64(n)))
    require(len(p) == n // 2 + 1, "periodogram length")
    for k in range(n // 2 + 1):
        var want = 32.0 if k == 8 else 0.0
        _close64(Float64(p[k]), want, 1e-4, "periodogram of a bin-8 cosine at " + String(k))
    # a constant (detrend constant) and a ramp (detrend linear): zero spectra, Welch segments of 16 with overlap 8
    var cst = List[Float32](length=n, fill=Float32(2.5))
    var ramp = List[Float32]()
    for t in range(n):
        ramp.append(Float32(t) * Float32(0.25) - Float32(3))
    var hann16 = _f32(window_values(_spec(WIN_HANN), 16, False))
    var pc = _welch(cst, 1, n, hann16, 7, 8, 16, SIG_DETREND_CONSTANT, True, Float32(1))
    for k in range(len(pc)):
        require(pc[k] == Float32(0), "the spectrum of a constant is zero at " + String(k))
    var pr = _welch(ramp, 1, n, hann16, 7, 8, 16, SIG_DETREND_LINEAR, True, Float32(1))
    for k in range(len(pr)):
        _close64(Float64(pr[k]), 0.0, 1e-9, "the spectrum of a detrended ramp at " + String(k))
    # two-sided = one-sided undoubled and mirrored (odd nfft 21: Bluestein; no Nyquist point)
    var y = _signal(2, 50, 37)
    var w12 = _f32(window_values(_spec(WIN_HAMMING), 12, False))
    var one = _welch(y, 2, 50, w12, 6, 7, 21, SIG_DETREND_NONE, True, Float32(0.5))
    var two = _welch(y, 2, 50, w12, 6, 7, 21, SIG_DETREND_NONE, False, Float32(0.5))
    for l in range(2):
        require(two[l * 21] == one[l * 11], "two-sided DC equals one-sided DC")
        for k in range(1, 11):
            _close64(Float64(one[l * 11 + k]), 2.0 * Float64(two[l * 21 + k]), 1e-6 * (1.0 + abs(Float64(one[l * 11 + k]))),
                     "one-sided = 2 x two-sided at " + String(k))
            _close64(Float64(two[l * 21 + k]), Float64(two[l * 21 + 21 - k]),
                     1e-6 * (1.0 + abs(Float64(two[l * 21 + k]))), "two-sided spectrum mirrored at " + String(k))


def check_kept_spectra() raises:
    # a one at the first place of the first segment of four and at the second place of the second: the transforms are 1 and
    # exp(-i pi k / 2), k = 0, 1, 2, and the power their mean square, doubled at k = 1
    var c = _Call(SIG_OP_WELCH, [Float32(1), 0, 0, 0, 0, 1, 0, 0], List[Float32](length=4, fill=Float32(1)), List[Float32](),
                  1, 8, 3, 2)
    c.words[12] = Int64(4)
    c.words[13] = Int64(4)
    c.words[14] = Int64(4)
    c.words[15] = Int64(SIG_DETREND_NONE)
    c.words[17] = Int64(1)
    c.words[18] = Int64(Int(bitcast[DType.uint32](Float32(1))))
    var spectra = List[Float32]()
    var p = _run(c, 3, 12, spectra)
    var power: List[Float64] = [1, 2, 1]
    var want: List[Float64] = [1, 0, 1, 0, 1, 0, 1, 0, 0, -1, -1, 0]
    for k in range(3):
        _close64(Float64(p[k]), power[k], 1e-6, "the power beside kept spectra at " + String(k))
    for i in range(12):
        _close64(Float64(spectra[i]), want[i], 1e-6, "the kept spectra, word " + String(i))


def _requested_periodogram(n: Int, code: Int, given: List[Float64], fs: Float64) raises -> List[Float32]:
    """The one-sided density of n ones, the window and the scale made by RUN (signal/window_units.mojo THE REQUEST)."""
    var keep = n // 2 + 1
    var c = _Call(SIG_OP_WELCH, List[Float32](length=n, fill=Float32(1)), List[Float32](), List[Float32](), 1, n, keep, 1)
    var values = given.copy()
    var request = List[WindowAsk]()
    request.append(WindowAsk(values, code, WS_DENSITY, dw(fs)))
    c.words[3] = Int64(0)  # the request brings the window
    c.words[12] = Int64(n)
    c.words[13] = Int64(n)
    c.words[14] = Int64(n)
    c.words[15] = Int64(SIG_DETREND_NONE)
    c.words[16] = Int64(Int(request.unsafe_ptr()))
    c.words[17] = Int64(1)
    var zf = List[Float32]()
    var got = _run(c, keep, 0, zf)
    _ = len(request)  # read by RUN
    _ = len(values)
    return got^


def check_window_request() raises:
    # ones through a boxcar: |X_0|^2 / (fs sum w^2) = n^2 / (fs n) = n / fs; 600 points are three runs of the sums (two
    # levels), 65600 points 257 runs (three levels)
    var none = List[Float64]()
    var p = _requested_periodogram(600, WIN_BOXCAR, none, 2.0)
    _close64(Float64(p[0]), 300.0, 1e-3, "periodogram of 600 ones at 0 Hz")
    var long = _requested_periodogram(65600, WIN_BOXCAR, none, 4.0)
    _close64(Float64(long[0]), 16400.0, 0.1, "periodogram of 65600 ones at 0 Hz")
    # a periodic Hann window of n points: sum w = n / 2, sum w^2 = 3 n / 8, so 0 Hz holds (n / 2)^2 / (3 n / 8) = 2 n / 3
    var h = _requested_periodogram(600, WIN_HANN, none, 1.0)
    _close64(Float64(h[0]), 400.0, 1e-2, "Hann periodogram of 600 ones at 0 Hz")
    # the same window given by its values: the same words
    var values = _requested_periodogram(600, WIN_BOXCAR, window_values(_spec(WIN_HANN), 600, False), 1.0)
    assert_same_words[DType.float32](values, h, "a window by its values and by its name")
    _check_axes()


def _check_axes() raises:
    """The axes of a request (signal/window_units.mojo THE AXES), by hand: 5 points at fs = 2 are 0, 0.4, 0.8, -0.8, -0.4;
    (2 + 2 s) / 2 - 1 is s, over more points than one task or block of threads holds."""
    var n = 700
    var c = _Call(SIG_OP_WELCH, List[Float32](length=5, fill=Float32(1)), List[Float32](), List[Float32](), 1, 5, 5, 1)
    var none = List[Float64]()
    var freq = List[UInt64](length=5, fill=0)
    var time = List[UInt64](length=n, fill=0)
    var request = List[WindowAsk]()
    request.append(WindowAsk(none, WIN_BOXCAR, WS_DENSITY, dw(Float64(2))))
    request[0].axis0 = frequency_axis(freq.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), 5, 5, False, 2.0)
    request[0].axis1 = segment_axis(time.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n, 2.0, 2, 1.0, 2.0)
    c.words[3] = Int64(0)  # the request brings the window
    c.words[12] = Int64(5)
    c.words[13] = Int64(5)
    c.words[14] = Int64(5)
    c.words[15] = Int64(SIG_DETREND_NONE)
    c.words[16] = Int64(Int(request.unsafe_ptr()))
    c.words[17] = Int64(0)
    var zf = List[Float32]()
    var pxx = _run(c, 5, 0, zf)
    _ = len(request)  # read by RUN
    _ = len(none)
    _close64(Float64(pxx[0]), 2.5, 1e-5, "periodogram of 5 ones at 0 Hz")
    var want: List[Float64] = [0.0, 0.4, 0.8, -0.8, -0.4]
    for k in range(5):
        _close64(dv(freq[k]), want[k], 1e-15, "fftfreq(5, 1 / 2) at " + String(k))
    for s in range(n):
        require(dv(time[s]) == Float64(s), "segment time " + String(s))


def check_stft_istft() raises:
    var n = 200
    var x = _signal(1, n, 41)
    var w64 = window_values(_spec(WIN_HANN), 32, False)
    var w = _f32(w64)
    # stft: boundary zeros (edge 16), padded to 240, 14 segments of 32 with step 16, scale 1 / sum(w) = 1 / 16
    var c = _Call(SIG_OP_STFT, x.copy(), w.copy(), List[Float32](), 1, n, 17, 14)
    c.words[12] = Int64(32)
    c.words[13] = Int64(16)
    c.words[14] = Int64(32)
    c.words[15] = Int64(SIG_DETREND_NONE)
    c.words[17] = Int64(1)
    c.words[18] = Int64(Int(bitcast[DType.uint32](Float32(1.0 / 16.0))))
    c.words[19] = Int64(SIG_STFT_COMPLEX)
    c.words[20] = Int64(16)
    c.words[21] = Int64(PAD_ZEROS)
    c.words[22] = Int64(240)
    var zf = List[Float32]()
    var z = _run(c, 2 * 17 * 14, 0, zf)
    # istft: fac = w x 16, norm = the summed squared window over the overlapping segments, crop 16, 208 outputs
    var fac = List[Float32]()
    for i in range(32):
        fac.append(Float32(w64[i] * 16.0))
    var norm = List[Float32]()
    for j in range(208):
        var acc = Float64(0)
        for s in range(14):
            var i = j + 16 - s * 16
            if i >= 0 and i < 32:
                acc += w64[i] * w64[i]
        norm.append(Float32(acc if acc > 1e-10 else 1.0))
    var ci = _Call(SIG_OP_ISTFT, z^, fac^, List[Float32](), 1, 17, 208, 14)
    ci.words[12] = Int64(32)
    ci.words[13] = Int64(16)
    ci.words[14] = Int64(32)
    ci.words[20] = Int64(16)
    ci.set_c(norm^)
    var back = _run(ci, 208, 0, zf)
    for t in range(n):
        _close64(Float64(back[t]), Float64(x[t]), 2e-5, "istft(stft(x)) at " + String(t))
    # csd(x, x) = welch(x), bit for bit, imaginary part zero
    var y = _signal(2, 64, 43)
    var h16 = _f32(window_values(_spec(WIN_HANN), 16, False))
    var pw = _welch(y, 2, 64, h16, 7, 8, 16, SIG_DETREND_CONSTANT, True, Float32(0.125))
    var cc = _Call(SIG_OP_CSD, y.copy(), h16.copy(), List[Float32](), 2, 64, 9, 7)
    cc.words[12] = Int64(16)
    cc.words[13] = Int64(8)
    cc.words[14] = Int64(16)
    cc.words[15] = Int64(SIG_DETREND_CONSTANT)
    cc.words[17] = Int64(1)
    cc.words[18] = Int64(Int(bitcast[DType.uint32](Float32(0.125))))
    cc.words[22] = Int64(Int(y.unsafe_ptr()))
    var pc = _run(cc, 2 * 2 * 9, 0, zf)
    for i in range(2 * 9):
        require(pc[2 * i] == pw[i], "csd(x, x) real part = welch(x) at " + String(i))
        require(pc[2 * i + 1] == Float32(0), "csd(x, x) imaginary part = 0 at " + String(i))
    _ = len(y)
    # the spectrogram of a constant, detrend constant: zero
    var cst = List[Float32](length=64, fill=Float32(-1.25))
    var cs = _Call(SIG_OP_STFT, cst^, h16.copy(), List[Float32](), 1, 64, 9, 7)
    cs.words[12] = Int64(16)
    cs.words[13] = Int64(8)
    cs.words[14] = Int64(16)
    cs.words[15] = Int64(SIG_DETREND_CONSTANT)
    cs.words[17] = Int64(1)
    cs.words[18] = Int64(Int(bitcast[DType.uint32](Float32(1))))
    cs.words[19] = Int64(SIG_STFT_PSD)
    cs.words[21] = Int64(PAD_NONE)
    cs.words[22] = Int64(64)
    var sx = _run(cs, 9 * 7, 0, zf)
    for i in range(9 * 7):
        require(sx[i] == Float32(0), "the spectrogram of a constant is zero at " + String(i))


def check_wavelets() raises:
    var r3 = sqrt64(3.0)
    var d = 4.0 * sqrt64(2.0)
    var want: List[Float64] = [(1.0 + r3) / d, (3.0 + r3) / d, (3.0 - r3) / d, (1.0 - r3) / d]
    var h2 = daubechies_rec_lo(2)
    for i in range(4):
        _close64(h2[i], want[i], 1e-14, "db2 closed form, tap " + String(i))
    for order in range(1, 9):
        var h = daubechies_rec_lo(order)
        require(len(h) == 2 * order, "db" + String(order) + " length")
        var s0 = Float64(0)
        for i in range(len(h)):
            s0 += h[i]
        _close64(s0, sqrt64(2.0), 1e-13, "db" + String(order) + " sum")
        for m in range(order):
            var acc = Float64(0)
            for k in range(len(h) - 2 * m):
                acc += h[k] * h[k + 2 * m]
            _close64(acc, 1.0 if m == 0 else 0.0, 1e-12, "db" + String(order) + " orthonormal shift " + String(m))
        for pw in range(order):
            var acc = Float64(0)
            for k in range(len(h)):
                var sign = 1.0 if k % 2 == 0 else -1.0
                acc += sign * pow(Float64(k), Float64(pw)) * h[k]
            _close64(acc, 0.0, 1e-8 * pow(Float64(len(h)), Float64(pw)), "db" + String(order) + " moment " + String(pw))
    # by hand: sym2 is db2; bior1.3 is (1, 1) / sqrt 2 with zeros and ((1 + w)/2)^3 (1 + 2 y) sqrt 2 =
    # (-1, 1, 8, 8, 1, -1) sqrt(2) / 16
    require(wavelet_order("sym2") == 2 and wavelet_order("db99x") == -1 and wavelet_order("db39") == -1, "wavelet names")
    require(wavelet_order("bior2.2") == WAVE_BIOR + 3 and wavelet_order("rbio6.8") == WAVE_RBIO + 14, "wavelet pairs")
    var b13 = WaveletFilters(wavelet_order("bior1.3"))
    var dec13: List[Float64] = [-1.0, 1.0, 8.0, 8.0, 1.0, -1.0]
    var rec13: List[Float64] = [0.0, 0.0, 8.0, 8.0, 0.0, 0.0]
    for i in range(6):
        _close64(b13.dec_lo[i], dec13[i] * sqrt64(2.0) / 16.0, 1e-15, "bior1.3 dec_lo, tap " + String(i))
        _close64(b13.rec_lo[i], rec13[i] * sqrt64(2.0) / 16.0, 1e-15, "bior1.3 rec_lo, tap " + String(i))
    # idwt(dwt(x)) = x for every order and mode
    var n = 37
    var x = _signal(2, n, 53)
    var modes: List[Int] = [SIG_EXT_ZERO, SIG_EXT_SYMMETRIC, SIG_EXT_PERIODIC, SIG_EXT_REFLECT, SIG_EXT_ANTISYMMETRIC]
    for order in range(1, 9):
        var f = WaveletFilters(order)
        var flen = 2 * order
        var nc = (n + flen - 1) // 2
        for mi in range(len(modes)):
            var c = _Call(SIG_OP_DWT, x.copy(), _f32(f.dec_lo), _f32(f.dec_hi), 2, n, nc, flen)
            c.words[12] = Int64(modes[mi])
            var cd = List[Float32]()
            var ca = _run(c, 2 * nc, 2 * nc, cd)
            var full = 2 * nc - flen + 2
            var ci = _Call(SIG_OP_IDWT, ca^, _f32(f.rec_lo), _f32(f.rec_hi), 2, nc, full, flen)
            var dd = List[Float32]()
            for i in range(2 * nc):
                dd.append(cd[i])
            ci.set_zi(dd^)
            ci.words[13] = Int64(nc)
            var zf = List[Float32]()
            var back = _run(ci, 2 * full, 0, zf)
            for l in range(2):
                for t in range(n):
                    _close64(Float64(back[l * full + t]), Float64(x[l * n + t]), 2e-5,
                             "idwt(dwt(x)) db" + String(order) + " mode " + String(modes[mi]) + " at " + String(t))
    _close64(wavelet_central(CwtTables(CWT_MORL, CWT_PRECISION).psi), 0.8125, 1e-15, "morl central frequency")
    _close64(wavelet_central(CwtTables(CWT_MEXH, CWT_PRECISION).psi), 0.25, 1e-15, "mexh central frequency")


def check_changepoints() raises:
    _close64(lgamma64(1.0), 0.0, 1e-14, "lgamma(1)")
    _close64(lgamma64(0.5), 0.5723649429247001, 1e-14, "lgamma(1/2)")
    _close64(lgamma64(10.0), 12.801827480081469, 1e-13, "lgamma(10)")
    # CUSUM of a step: exact sums
    var x = List[Float32]()
    for t in range(10):
        x.append(Float32(0) if t < 5 else Float32(1))
    var c = _Call(SIG_OP_CUSUM, x^, List[Float32](), List[Float32](), 1, 10, 10, 1)
    c.words[3] = Int64(0)
    c.words[18] = Int64(Int(bitcast[DType.uint32](Float32(0))))
    c.words[19] = Int64(Int(bitcast[DType.uint32](Float32(0.25))))
    var neg = List[Float32]()
    var pos = _run(c, 10, 10, neg)
    var want: List[Float32] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 1.5, 2.25, 3.0, 3.75]
    assert_same_words[DType.float32](pos, want, "CUSUM upper sums of a step")
    for t in range(10):
        require(neg[t] == Float32(0), "CUSUM lower sums of a rising step are zero")
    # PELT: two steps, no noise
    var sig = List[Float64]()
    for t in range(60):
        sig.append(0.0 if t < 20 else (5.0 if t < 40 else -2.0))
    var out = List[Int64](length=61, fill=Int64(0))
    pelt_run(Int(sig.unsafe_ptr()), 60, 1, 2, 5, 1.0, Int(out.unsafe_ptr()))
    require(out[0] == 3 and out[1] == 20 and out[2] == 40 and out[3] == 60, "PELT breakpoints [20, 40, 60]")
    # BOCPD: every column sums to 1; the run length restarts after the jump
    var data = List[Float64]()
    for t in range(40):
        data.append(0.0 if t < 20 else 6.0)
    var rr = List[Float64](length=41 * 41, fill=Float64(0))
    var mx = List[Int64](length=41, fill=Int64(-1))
    bocpd_run(Int(data.unsafe_ptr()), 40, 100.0, 0.1, 0.01, 1.0, 0.0, Int(rr.unsafe_ptr()), Int(mx.unsafe_ptr()))
    for t in range(41):
        var sum = Float64(0)
        for r in range(41):
            sum += rr[r * 41 + t]
        _close64(sum, 1.0, 1e-12, "BOCPD column " + String(t) + " sums to 1")
    require(Int(mx[19]) >= 15 and Int(mx[25]) <= 6, "BOCPD run length restarts after the jump")
    _ = len(sig)
    _ = len(data)


def _design_run(kind: Int, var x: List[Float64], n_out: Int, ints: List[Int], floats: List[Float64]) raises -> List[
        UInt64]:
    """`_design_run_diff`, raising on a device / host word difference."""
    var diff = String("")
    var y = _design_run_diff(kind, x^, n_out, ints, floats, diff)
    require(diff.byte_length() == 0, diff)
    return y^


def _design_run_diff(kind: Int, var x: List[Float64], n_out: Int, ints: List[Int], floats: List[Float64],
                     mut diff: String) raises -> List[UInt64]:
    """One SIG_OP_DESIGN program (lane gpu-owed-2) through this binary's column; on the GPU build also through the
    host column, status compared (raises) and words compared: `diff` receives the differing words (empty when they
    all agree; the caller decides). ints: p0 .. p3, floats: w19, w20 (bits), then w21 as an Int in ints[4]."""
    var y = List[UInt64](length=n_out, fill=UInt64(7))
    var status = List[Int64](length=1, fill=Int64(-7))
    var words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    words[0] = Int64(SIG_OP_DESIGN)
    words[1] = Int64(Int(x.unsafe_ptr())) if len(x) > 0 else Int64(0)
    words[2] = Int64(Int(y.unsafe_ptr()))
    words[6] = Int64(Int(status.unsafe_ptr()))
    words[7] = Int64(1)
    words[8] = Int64(1)
    words[9] = Int64(len(x))
    words[10] = Int64(n_out)
    words[11] = Int64(kind)
    for i in range(4):  # p0 .. p3
        words[12 + i] = Int64(ints[i])
    words[19] = bitcast[DType.int64](floats[0])
    words[20] = bitcast[DType.int64](floats[1])
    words[21] = Int64(ints[4])
    comptime if CPU_COLUMN_BUILD:
        sig_run_host(sig_program_read(Int(words.unsafe_ptr()), len(words)))
        _ = words^
    else:
        sig_run_device(sig_program_read(Int(words.unsafe_ptr()), len(words)))
        var hy = List[UInt64](length=n_out, fill=UInt64(7))
        var hs = List[Int64](length=1, fill=Int64(-7))
        words[2] = Int64(Int(hy.unsafe_ptr()))
        words[6] = Int64(Int(hs.unsafe_ptr()))
        sig_run_host(sig_program_read(Int(words.unsafe_ptr()), len(words)))
        _ = words^
        require(status[0] == hs[0], "design kind " + String(kind) + ": device vs host status")
        # every differing word with both values, so one GPU run shows which values depart (lanes w70-signal,
        # w70a-signal: the first mismatch alone hid whether k, the zeros or only some poles differ)
        var words_diff = String("")
        var ndiff = 0
        for i in range(n_out):  # every output word
            if y[i] != hy[i]:
                ndiff += 1
                if ndiff <= 12:
                    words_diff += (" | word " + String(i) + ": device " + hex(y[i]) + " ("
                                   + String(bitcast[DType.float64](y[i])) + ") host " + hex(hy[i]) + " ("
                                   + String(bitcast[DType.float64](hy[i])) + ")")
        if ndiff > 0:
            diff = ("[design kind " + String(kind) + " form " + String(ints[4]) + " analog " + String(ints[3])
                    + ": device vs host: " + String(ndiff) + " of " + String(n_out) + " words differ" + words_diff
                    + "] ")
    require(status[0] == 0, "design kind " + String(kind) + ": status " + String(status[0]))
    _ = len(x)
    return y^


def check_design_programs() raises:
    """lane gpu-owed-2: the seven designs as SIG_OP_DESIGN programs equal the float64-list forms (the host column's
    same units) word for word, and on the GPU build the device column equals the host column."""
    var none = List[Float64]()
    var codes: List[Int] = [WIN_HANN, WIN_KAISER, WIN_TUKEY, WIN_BLACKMANHARRIS, WIN_GENERAL_GAUSSIAN]
    for c in range(len(codes)):  # the windows
        var spec = WinSpec(codes[c], Float64(2.5) if codes[c] != WIN_TUKEY else Float64(0.3), Float64(3), 2
                           if codes[c] == WIN_GENERAL_GAUSSIAN else (1 if codes[c] != WIN_HANN else 0), False)
        for sym in range(2):  # periodic, symmetric
            var want = window_values(spec, 37, sym == 1)
            var ints: List[Int] = [spec.code, spec.count, 0, sym, 0]
            var fl: List[Float64] = [spec.p0, spec.p1]
            var got = _design_run(DS_WINDOW, none.copy(), 37, ints, fl)
            for i in range(37):  # the points
                require(got[i] == bitcast[DType.uint64](want[i]), "window program point " + String(i))
    var cut: List[Float64] = [0.2, 0.5]
    var h = firwin_design(33, cut, _spec(WIN_BLACKMAN), False, True)
    var edges: List[Float64] = [0.2, 0.5]
    var fints: List[Int] = [WIN_BLACKMAN, 0, 0, 1, 0]
    var ffl: List[Float64] = [0.0, 0.0]
    var gh = _design_run(DS_FIRWIN, edges^, 33, fints, ffl)
    for i in range(33):  # the taps
        require(gh[i] == bitcast[DType.uint64](h[i]), "firwin program tap " + String(i))
    var band: List[Float64] = [0.2, 0.45]
    var fb = iir_design(3, band, Float64(1), Float64(0), BT_BANDPASS, False, FT_CHEBY1, Float64(0), False)
    var sos = zpk2sos(fb)
    var nsec = len(sos) // 6
    var iints: List[Int] = [3, BT_BANDPASS, FT_CHEBY1, 0, IIR_SOS]
    var ifl: List[Float64] = [1.0, 0.0]
    # the same design as zeros, poles and gain first (lane w70-signal): on the GPU build a device / host difference
    # here is in the prototype, the band transform or the bilinear step; one that appears only in the sos form below
    # is in zpk2sos (cplxreal, the pairing, the sections)
    # and first of all the analog design (lane w70a-signal): a difference there is in the prototype (cheby1's
    # dpow10 / dasinh / dsinh / dcosh, the angles) or the band transform (its complex square roots); one that
    # appears only in the digital zpk below is in the prewarp (dtanpi) or the bilinear step (cw_div)
    # All three run before any of them fails, so one GPU log carries the whole split.
    var azpk_ints: List[Int] = [3, BT_BANDPASS, FT_CHEBY1, 1, IIR_ZPK]
    var azpk_diff = String("")
    _ = _design_run_diff(DS_IIR, band.copy(), iir_out_words(3, IIR_ZPK), azpk_ints, ifl, azpk_diff)
    var zpk_ints: List[Int] = [3, BT_BANDPASS, FT_CHEBY1, 0, IIR_ZPK]
    var zpk_diff = String("")
    _ = _design_run_diff(DS_IIR, band.copy(), iir_out_words(3, IIR_ZPK), zpk_ints, ifl, zpk_diff)
    var sos_diff = String("")
    var gs = _design_run_diff(DS_IIR, band.copy(), iir_out_words(3, IIR_SOS), iints, ifl, sos_diff)
    require(azpk_diff.byte_length() == 0 and zpk_diff.byte_length() == 0 and sos_diff.byte_length() == 0, azpk_diff + zpk_diff + sos_diff)
    require(Int(gs[1]) == nsec, "sos program sections")
    for i in range(6 * nsec):  # the sections' words
        require(gs[2 + i] == bitcast[DType.uint64](sos[i]), "sos program word " + String(i))
    var bb = zpk2tf_b(fb)
    var ints_ba: List[Int] = [3, BT_BANDPASS, FT_CHEBY1, 0, IIR_BA]
    var gba = _design_run(DS_IIR, band.copy(), iir_out_words(3, IIR_BA), ints_ba, ifl)
    for i in range(len(bb)):  # b
        require(gba[3 + i] == bitcast[DType.uint64](bb[i]), "ba program b word " + String(i))
    var bz: List[Float64] = [0.2, 0.3, 0.1]
    var az: List[Float64] = [1.0, -0.6, 0.2]
    var zi = lfilter_zi_design(bz, az)
    var xz: List[Float64] = [0.2, 0.3, 0.1, 1.0, -0.6, 0.2]
    var zints: List[Int] = [3, 3, 0, 0, 0]
    var gz = _design_run(DS_LFILTER_ZI, xz^, 2, zints, ffl)
    for i in range(2):  # the states
        require(gz[i] == bitcast[DType.uint64](zi[i]), "lfilter_zi program state " + String(i))
    var szi = sosfilt_zi_design(sos, nsec)
    var sints: List[Int] = [nsec, 0, 0, 0, 0]
    var gsz = _design_run(DS_SOSFILT_ZI, sos.copy(), 2 * nsec, sints, ffl)
    for i in range(2 * nsec):  # the states
        require(gsz[i] == bitcast[DType.uint64](szi[i]), "sosfilt_zi program state " + String(i))


def run_checks() raises:
    check_design_programs()
    check_sinpi_cospi()
    check_bessel_i0()
    check_windows()
    check_firwin()
    check_butter()
    check_cheby()
    check_lfilter()
    check_filtfilt()
    check_upfirdn()
    check_resample_poly_dc()
    check_welch()
    check_kept_spectra()
    check_window_request()
    check_stft_istft()
    check_wavelets()
    check_changepoints()
