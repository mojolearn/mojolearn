# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cross-spectral, time-frequency, jackknife and covariance functions' analytic checks (lane new-csp,
2026-12-06): properties that follow from the mathematics, through the entry's own decode (signal/cross_entry.mojo)
and the host column's runners (signal/host/cross_entry_host.mojo). The TestSuite wrapper is
checks/native_tests/signal_cross_check.mojo; the device column's equality is
checks/native_tests/signal_cross_device_check.mojo (its requests are built here: `cross_req_*`).

  coherence  two IDENTICAL channels: S_01 = S_00 word for word (the same products in the same order), its imaginary
             part 0, so the coherence is 1 (to the rounding of sqrt(s s) / sqrt(s s)) at every frequency
  CSD        Hermitian: S_ji = conj(S_ij) for two different channels (the same products, the imaginary part's two
             terms exchanged: equal and opposite words); the auto-spectra are positive
  TFR        a pure 10 Hz cosine (sfreq 100, 200 samples), freqs [5, 10, 15], n_cycles 10: at the middle time the
             10 Hz power exceeds the 5 and 15 Hz powers (each band, 4 f / n_cycles wide, misses 10 Hz); 'avg_power'
             of one epoch equals 'power' word for word (the same sum, divided by 1); 'itc' of one epoch is M = 3 (each
             taper's |z / |z|| is 1; MNE 1.13 sums the ITC over the tapers)
  jackknife  the variance is non-negative and the interval brackets the PSD (lower <= psd <= upper)
  covariances  one epoch of two orthogonal zero-mean channels: 'scm' = I, 'cov' = (4/3) I, 'corr' = I; 'lwf' and
             'oas' are (1 - lambda) S + lambda mu I with mu = 1 here (S = I): S itself, I
"""
from std.math import cos
from checks.native_tests.testsuite_cases import require
from signal.cross_entry import (
    CrossWords, cross_csd_decode, cross_tfr_decode, cross_jackknife_decode, cross_covariances_decode,
    CROSS_OP_CSD, CROSS_OP_COHERENCE, SIGNAL_CROSS_ADDRESSES, SIGNAL_CROSS_INTS, SIGNAL_CROSS_FLOATS,
)
from signal.host.cross_entry_host import cross_csd_host, cross_tfr_host, cross_jackknife_host
from signal.host.csp_host import csp_covariances_host
from signal.csp import COVS_SCM, COVS_COV, COVS_LWF, COVS_OAS, COVS_CORR
from signal.mt_cross import TFR_POWER, TFR_AVG_POWER, TFR_ITC, TFR_COMPLEX, TFR_PHASE, tfr_wavelets


struct CrossReq(Movable):
    """One call's request spans and its buffers."""
    var a: List[Int]
    var q: List[Int]
    var f: List[Float64]
    var x: List[Float32]
    var out: List[Float32]
    var out_im: List[Float32]
    var out2: List[Float32]
    var out3: List[Float32]
    var out4: List[Float32]
    var freqs: List[Float64]
    var cycles: List[Float64]
    var sizes: List[Int64]
    var result: List[Int]

    def __init__(out self):
        self.a = List[Int](length=SIGNAL_CROSS_ADDRESSES, fill=0)
        self.q = List[Int](length=SIGNAL_CROSS_INTS, fill=0)
        self.f = List[Float64](length=SIGNAL_CROSS_FLOATS, fill=0.0)
        self.x = List[Float32]()
        self.out = List[Float32]()
        self.out_im = List[Float32]()
        self.out2 = List[Float32]()
        self.out3 = List[Float32]()
        self.out4 = List[Float32]()
        self.freqs = List[Float64]()
        self.cycles = List[Float64]()
        self.sizes = List[Int64](length=2, fill=0)
        self.result = List[Int](length=1, fill=0)

    def words(self) -> CrossWords:
        return CrossWords(Int(self.a.unsafe_ptr()), Int(self.q.unsafe_ptr()), Int(self.f.unsafe_ptr()))


def cross_noise(i: Int) -> Float32:
    """A fixed pseudo-random sample (a 32-word table, read cyclically with a stride)."""
    var table: List[Float32] = [0.3, -1.2, 0.8, 0.1, -0.5, 1.7, -0.9, 0.4, 1.1, -0.2, -1.4, 0.6, 0.9, -0.7, 0.2, 1.3,
                                -1.1, 0.5, 0.05, -0.6, 1.0, -1.5, 0.7, 0.25, -0.35, 1.2, -0.8, 0.45, -1.0, 0.15, 0.95, -0.4]
    return table[(i * 7) % 32]


def cross_req_csd(op: Int, identical: Bool) -> CrossReq:
    """Two epochs x two channels x 64 samples at 64 Hz, the second channel equal to the first or another noise."""
    var r = CrossReq()
    var e = 2
    var c = 2
    var t = 64
    for ep in range(e):
        for ch in range(c):
            for k in range(t):
                var src = ep * 97 + k if (identical or ch == 0) else ep * 97 + k + 13
                r.x.append(cross_noise(src))
    var keep = t // 2 + 1
    r.out = List[Float32](length=keep * c * c, fill=Float32(0))
    r.out_im = List[Float32](length=keep * c * c, fill=Float32(0))
    r.freqs = List[Float64](length=keep, fill=0.0)
    r.a[0] = Int(r.x.unsafe_ptr())
    r.a[1] = Int(r.out.unsafe_ptr())
    r.a[2] = Int(r.freqs.unsafe_ptr())
    r.a[3] = Int(r.sizes.unsafe_ptr())
    r.a[4] = Int(r.out_im.unsafe_ptr()) if op == CROSS_OP_CSD else 0
    r.q[0] = e
    r.q[1] = c
    r.q[2] = t
    r.q[3] = 1
    r.q[5] = -1
    r.q[6] = len(r.out)
    r.q[7] = keep
    r.q[8] = 250
    r.f[0] = 64.0
    r.f[2] = 1.0e308
    r.f[3] = -1.0
    r.f[5] = -1.0e308
    r.f[6] = 1.0e308
    return r^


def cross_req_tfr(output: Int, epochs: Int) -> CrossReq:
    """A pure 10 Hz cosine at 100 Hz, 200 samples, in every epoch; freqs [5, 10, 15], n_cycles 10."""
    var r = CrossReq()
    var t = 200
    for _e in range(epochs):
        for k in range(t):
            r.x.append(Float32(cos(2.0 * 3.141592653589793 * 10.0 * Float64(k) / 100.0)))
    r.freqs = [5.0, 10.0, 15.0]
    r.cycles = [10.0]
    var words = 3 * t * (epochs if output == TFR_POWER else 1)
    r.out = List[Float32](length=words, fill=Float32(0))
    r.a[0] = Int(r.x.unsafe_ptr())
    r.a[1] = Int(r.freqs.unsafe_ptr())
    r.a[2] = Int(r.cycles.unsafe_ptr())
    r.a[3] = Int(r.out.unsafe_ptr())
    r.q[0] = epochs
    r.q[1] = 1
    r.q[2] = t
    r.q[3] = 3
    r.q[4] = 1
    r.q[5] = 1
    r.q[6] = 1
    r.q[7] = 1
    r.q[8] = output
    r.q[9] = words
    r.f[0] = 100.0
    r.f[1] = 4.0
    return r^


def cross_req_jackknife() -> CrossReq:
    var r = CrossReq()
    var s = 3
    var t = 128
    for i in range(s * t):
        r.x.append(cross_noise(i + i // 5))
    var keep = t // 2 + 1
    r.out = List[Float32](length=s * keep, fill=Float32(0))
    r.out2 = List[Float32](length=s * keep, fill=Float32(0))
    r.out3 = List[Float32](length=s * keep, fill=Float32(0))
    r.out4 = List[Float32](length=s * keep, fill=Float32(0))
    r.freqs = List[Float64](length=keep, fill=0.0)
    r.a[0] = Int(r.x.unsafe_ptr())
    r.a[1] = Int(r.out.unsafe_ptr())
    r.a[2] = Int(r.out2.unsafe_ptr())
    r.a[3] = Int(r.out3.unsafe_ptr())
    r.a[4] = Int(r.out4.unsafe_ptr())
    r.a[5] = Int(r.freqs.unsafe_ptr())
    r.a[6] = Int(r.sizes.unsafe_ptr())
    r.q[0] = s
    r.q[1] = t
    r.q[2] = 1
    r.q[5] = s * keep
    r.q[6] = keep
    r.f[0] = 128.0
    r.f[2] = 1.0e308
    r.f[3] = -1.0
    r.f[4] = 0.05
    return r^


def check_coherence_identical() raises:
    var r = cross_req_csd(CROSS_OP_COHERENCE, True)
    cross_csd_host(cross_csd_decode(CROSS_OP_COHERENCE, r.words()), Int(r.result.unsafe_ptr()))
    var nf = Int(r.sizes[0])
    require(nf == 32, "coherence: 1 .. 32 Hz kept (no DC), got " + String(nf))
    for i in range(nf * 4):
        require(abs(Float64(r.out[i]) - 1.0) <= 1e-5, "coherence of identical channels != 1 at word " + String(i)
                + ": " + String(r.out[i]))


def check_csd_hermitian() raises:
    var r = cross_req_csd(CROSS_OP_CSD, False)
    cross_csd_host(cross_csd_decode(CROSS_OP_CSD, r.words()), Int(r.result.unsafe_ptr()))
    var nf = Int(r.sizes[0])
    for fo in range(nf):
        var b = fo * 4
        require(r.out[b + 1] == r.out[b + 2] and r.out_im[b + 1] == -r.out_im[b + 2],
                "CSD not Hermitian at frequency " + String(fo))
        require(r.out[b] > Float32(0) and r.out[b + 3] > Float32(0) and r.out_im[b] == Float32(0),
                "CSD auto-spectra not positive real at frequency " + String(fo))


def check_tfr_tone() raises:
    var r = cross_req_tfr(TFR_POWER, 1)
    cross_tfr_host(cross_tfr_decode(r.words()))
    var p5 = r.out[100]
    var p10 = r.out[200 + 100]
    var p15 = r.out[400 + 100]
    require(p10 > p5 and p10 > p15, "TFR of a 10 Hz tone: power 5 / 10 / 15 Hz = " + String(p5) + " / " + String(p10)
            + " / " + String(p15))
    var a = cross_req_tfr(TFR_AVG_POWER, 1)
    cross_tfr_host(cross_tfr_decode(a.words()))
    for i in range(3 * 200):
        require(a.out[i] == r.out[i], "avg_power of one epoch != power at word " + String(i))
    var itc = cross_req_tfr(TFR_ITC, 1)
    cross_tfr_host(cross_tfr_decode(itc.words()))
    for i in range(50, 150):  # away from the edges (|z| > 0)
        require(abs(Float64(itc.out[200 + i]) - 3.0) <= 3e-5, "itc of one epoch != 3 (three tapers) at 10 Hz, time "
                + String(i))


def check_jackknife() raises:
    var r = cross_req_jackknife()
    cross_jackknife_host(cross_jackknife_decode(r.words()), Int(r.result.unsafe_ptr()))
    var cells = 3 * Int(r.sizes[0])
    require(Int(r.sizes[1]) >= 2, "jackknife: at least two tapers kept")
    for i in range(cells):
        require(r.out2[i] >= Float32(0), "jackknife variance < 0 at " + String(i))
        require(r.out3[i] <= r.out[i] and r.out[i] <= r.out4[i], "jackknife interval does not bracket the PSD at "
                + String(i))


def check_covariances() raises:
    var x: List[Float32] = [1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
    var codes: List[Int] = [COVS_SCM, COVS_COV, COVS_CORR, COVS_LWF, COVS_OAS]
    var want: List[Float64] = [1.0, 4.0 / 3.0, 1.0, 1.0, 1.0]
    for k in range(len(codes)):
        var out = List[Float32](length=4, fill=Float32(-7))
        _ = csp_covariances_host(Int(x.unsafe_ptr()), 1, 2, 4, codes[k], Int(out.unsafe_ptr()))
        require(abs(Float64(out[0]) - want[k]) <= 1e-6 and abs(Float64(out[1])) <= 1e-6 and abs(Float64(out[2])) <= 1e-6
                and abs(Float64(out[3]) - want[k]) <= 1e-6, "covariances estimator " + String(codes[k]) + ": "
                + String(out[0]) + " " + String(out[1]) + " " + String(out[3]))


def cross_req_tfr_full(output: Int, decim: Int, use_fft: Bool, var freqs: List[Float64]) -> CrossReq:
    """AUDIT (audit-new-csp): the 10 Hz tone of `cross_req_tfr` (one epoch) for any output (complex sized in
    elements: the (re, im) pairs of M = 3 tapers), decim and use_fft."""
    var r = cross_req_tfr(TFR_POWER, 1)
    var t = 200
    var nf = len(freqs)
    var step = decim if decim > 0 else -decim
    var tout = (t + step - 1) // step
    var elements = nf * tout
    if output == TFR_COMPLEX or output == TFR_PHASE:
        elements = 3 * nf * tout
    var words = 2 * elements if output == TFR_COMPLEX else elements
    r.freqs = freqs^
    r.out = List[Float32](length=words, fill=Float32(0))
    r.a[1] = Int(r.freqs.unsafe_ptr())
    r.a[3] = Int(r.out.unsafe_ptr())
    r.q[3] = nf
    r.q[6] = 1 if use_fft else 0
    r.q[7] = decim
    r.q[8] = output
    r.q[9] = elements
    return r^


def check_tfr_complex_and_decim() raises:
    """AUDIT (audit-new-csp): output='power' is the weighted sum over the 3 tapers of |complex|^2, weight
    g_m = 2 lambda_m / sum lambda (MNE 1.13 `_time_frequency_loop`: the same coefficients; the weights read from the
    wavelet plan, `tfr_wavelets`); 'phase' is atan2 of the complex pair; decim = 2 keeps times 0, 2, 4, ... and
    decim = -3 keeps 199, 196, ... of the decim = 1 words exactly (the same cells at those times)."""
    var p = cross_req_tfr_full(TFR_POWER, 1, True, [5.0, 10.0, 15.0])
    cross_tfr_host(cross_tfr_decode(p.words()))
    var z = cross_req_tfr_full(TFR_COMPLEX, 1, True, [5.0, 10.0, 15.0])
    cross_tfr_host(cross_tfr_decode(z.words()))
    var plan = tfr_wavelets(100.0, [5.0, 10.0, 15.0], [10.0], 4.0, True, 200, True)
    require(plan.tapers == 3, "time_bandwidth 4: three tapers, got " + String(plan.tapers))
    for fo in range(3):
        var gsum = 0.0
        for m in range(3):
            gsum += Float64(plan.offset[9 + m * 3 + fo])
        require(abs(gsum - 2.0) <= 1e-6, "the power weights of f " + String(fo) + " sum to 2: " + String(gsum))
        for tt in range(40, 160, 7):  # interior times
            var s = 0.0
            for m in range(3):
                var at = 2 * ((m * 3 + fo) * 200 + tt)
                s += Float64(plan.offset[9 + m * 3 + fo]) * (Float64(z.out[at]) ** 2 + Float64(z.out[at + 1]) ** 2)
            var want = Float64(p.out[fo * 200 + tt])
            require(abs(s - want) <= 1e-4 * (1.0 + want), "complex -> power at f " + String(fo) + " t "
                    + String(tt))
    var d2 = cross_req_tfr_full(TFR_POWER, 2, True, [5.0, 10.0, 15.0])
    cross_tfr_host(cross_tfr_decode(d2.words()))
    for fo in range(3):
        for to in range(100):
            require(d2.out[fo * 100 + to] == p.out[fo * 200 + 2 * to], "decim 2 != every 2nd time")
    var dn = cross_req_tfr_full(TFR_POWER, -3, True, [5.0, 10.0, 15.0])
    cross_tfr_host(cross_tfr_decode(dn.words()))
    for fo in range(3):
        for to in range(67):
            require(dn.out[fo * 67 + to] == p.out[fo * 200 + 199 - 3 * to], "decim -3 != times 199, 196, ...")


def check_tfr_wavelet_length() raises:
    """AUDIT (audit-new-csp): MNE refuses when the FIRST frequency's wavelet is longer than the signal; a later longer
    one is a warning with use_fft (served) and a refusal without it."""
    # w51-native (job 0105 signal_cross_check "Nyquist freq of the data (0.0 Hz), got 2.0 Hz"): CrossWords holds raw
    # addresses into the request's lists, and Mojo frees a local at its last named use: `ok` was last named in
    # `ok.words()`, so its freqs / q / f lists were freed before the decode read them (garbage frequencies and sfreq).
    # Each request is named again after its call (AGENTS.md part 6).
    var ok = cross_req_tfr_full(TFR_POWER, 1, True, [10.0, 2.0])  # 2 Hz x 10 cycles = 500 samples > 200
    cross_tfr_host(cross_tfr_decode(ok.words()))
    _ = len(ok.out)
    var refused = False
    try:
        var direct = cross_req_tfr_full(TFR_POWER, 1, False, [10.0, 2.0])
        cross_tfr_host(cross_tfr_decode(direct.words()))
        _ = len(direct.out)
    except e:
        refused = String(e).find("At least one of the wavelets (500) is longer than the signal (200)") >= 0
    require(refused, "use_fft=False with a long wavelet: _get_nfft's refusal")
    refused = False
    try:
        var first = cross_req_tfr_full(TFR_POWER, 1, True, [2.0, 10.0])
        cross_tfr_host(cross_tfr_decode(first.words()))
        _ = len(first.out)
    except e:
        refused = String(e).find("At least one of the wavelets is longer than the signal. Use a longer") >= 0
    require(refused, "the first wavelet longer than the signal: _compute_tfr's refusal")


def check_csd_nfft_adaptive() raises:
    """AUDIT (audit-new-csp): n_fft equal to the window is n_fft=None word for word; n_fft = 2 T doubles the grid
    (1 .. 32 Hz at 0.5 Hz: 64 kept); adaptive weights on two IDENTICAL channels keep the coherence 1 (each epoch's
    two signals have the same d_k, so S_01 = S_00 word for word)."""
    var a = cross_req_csd(CROSS_OP_CSD, False)
    cross_csd_host(cross_csd_decode(CROSS_OP_CSD, a.words()), Int(a.result.unsafe_ptr()))
    var b = cross_req_csd(CROSS_OP_CSD, False)
    b.q[5] = 64
    cross_csd_host(cross_csd_decode(CROSS_OP_CSD, b.words()), Int(b.result.unsafe_ptr()))
    for i in range(32 * 4):
        require(a.out[i] == b.out[i] and a.out_im[i] == b.out_im[i], "n_fft = T != n_fft None at word " + String(i))
    var c = cross_req_csd(CROSS_OP_CSD, False)
    c.q[5] = 128
    c.out = List[Float32](length=65 * 4, fill=Float32(0))
    c.out_im = List[Float32](length=65 * 4, fill=Float32(0))
    c.freqs = List[Float64](length=65, fill=0.0)
    c.a[1] = Int(c.out.unsafe_ptr())
    c.a[2] = Int(c.freqs.unsafe_ptr())
    c.a[4] = Int(c.out_im.unsafe_ptr())
    c.q[6] = len(c.out)
    c.q[7] = 65
    cross_csd_host(cross_csd_decode(CROSS_OP_CSD, c.words()), Int(c.result.unsafe_ptr()))
    require(Int(c.sizes[0]) == 64 and abs(c.freqs[0] - 0.5) <= 1e-12, "n_fft = 128: 64 frequencies from 0.5 Hz")
    var d = cross_req_csd(CROSS_OP_COHERENCE, True)
    d.q[4] = 1
    cross_csd_host(cross_csd_decode(CROSS_OP_COHERENCE, d.words()), Int(d.result.unsafe_ptr()))
    for i in range(Int(d.sizes[0]) * 4):
        require(abs(Float64(d.out[i]) - 1.0) <= 1e-5, "adaptive coherence of identical channels != 1 at " + String(i))


def run_checks() raises:
    check_coherence_identical()
    check_csd_hermitian()
    check_tfr_tone()
    check_jackknife()
    check_covariances()
    check_tfr_complex_and_decim()
    check_tfr_wavelet_length()
    check_csd_nfft_adaptive()
