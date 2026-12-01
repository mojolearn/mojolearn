# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SIGNAL LANES (mojolearn.signal, lane nf-signal, 2026-12-01). Loaded after functions.py (id order), whose
# `_functions_*` helpers they call at run time. Each lane calls the public functions through `ml` with no device=
# (the harness's device-bound view passes it) and hands its digests to `_functions_resident` with the "scalar"
# form: the signal functions take host buffers only, so the host-input call is the whole answer on both sides.
#
# LIGHT, DEDICATED FIXTURES (AGENTS.md "Verification has light fixtures"): three lines of 40 samples (or their
# transpose, for an inner axis), coefficient lists of a few words; each code path once: the FIR form and the DF2T
# form of lfilter, a[0] != 1, initial and final states, the sos cascade, every filtfilt extension, upfirdn's up /
# down / both, resample_poly's designed, named-window and given FIR, and every design and window family. Values are
# bounded fixture columns (tanh) plus a hashed stream, so no fixture makes them constant.


def _sig_x(X, seed):
    """Three lines of 40 samples, float32."""
    return _functions_mat(X, 3, 40, "fn-signal:" + seed)


def _sig_digest_words(m, before):
    """`m.digest_` as uint8 words (lane cov-nf-a, 2026-12-01), read again after the read-only calls that followed
    the first read (`before`): a digest that moved fails the cell; the words join the part, so both sides' digests
    must agree."""
    after = m.digest_
    if after != before:
        raise RuntimeError(f"{type(m).__name__}.digest_ moved across read-only calls: {before} -> {after}")
    return np.frombuffer(after.encode("ascii"), dtype=np.uint8)


@lane("fn-signal-lfilter")
def _(ml, X, yc, yr, Xh=None):
    """lfilter: the FIR form (a = [1], one output word per thread) with and without initial states, the DF2T form
    (a of three words) with states, a[0] = 2 (both divided by it), an inner axis (axis 0 of the (40, 3) transpose)."""
    x = _sig_x(X, "x")
    xt = np.ascontiguousarray(x.T)
    zi_fir = _functions_mat(X, 3, 3, "fn-signal:zi-fir")
    zi_iir = _functions_mat(X, 3, 2, "fn-signal:zi-iir")
    zi_inner = np.ascontiguousarray(_functions_mat(X, 3, 2, "fn-signal:zi-inner").T)
    b_fir = [0.25, 0.5, 0.25, -0.125]
    b = [0.2, 0.3, 0.1]
    a = [1.0, -0.6, 0.2]
    return _functions_resident(ml, "signal.lfilter", lambda p: dict(
        fir=_functions_d(ml.signal.lfilter(b_fir, [1.0], p(x))),
        fir_zi=_functions_d(ml.signal.lfilter(b_fir, [1.0], p(x), zi=p(zi_fir))),
        iir=_functions_d(ml.signal.lfilter(b, a, p(x))),
        iir_zi=_functions_d(ml.signal.lfilter(b, a, p(x), zi=p(zi_iir))),
        a0=_functions_d(ml.signal.lfilter([1.0, 0.5], [2.0, -0.4], p(x))),
        inner=_functions_d(ml.signal.lfilter(b, a, p(xt), axis=0, zi=p(zi_inner)))), form="scalar")


@lane("fn-signal-sos")
def _(ml, X, yc, yr, Xh=None):
    """sosfilt over a Butterworth (4 sections, lowpass) and a Chebyshev I (bandpass) cascade, with initial states
    (final states returned), and along axis 0."""
    x = _sig_x(X, "sx")
    sos = ml.signal.butter(8, 0.3, output="sos")
    sos_bp = ml.signal.cheby1(3, 1.0, [0.2, 0.5], btype="bandpass", output="sos")
    zi = np.ascontiguousarray(_functions_mat(X, 4, 6, "fn-signal:sos-zi").reshape(4, 3, 2))
    return _functions_resident(ml, "signal.sosfilt", lambda p: dict(
        low=_functions_d(ml.signal.sosfilt(sos, p(x))),
        band=_functions_d(ml.signal.sosfilt(sos_bp, p(x))),
        low_zi=_functions_d(ml.signal.sosfilt(sos, p(x), zi=p(zi))),
        axis0=_functions_d(ml.signal.sosfilt(sos_bp, p(np.ascontiguousarray(x.T)), axis=0))), form="scalar")


@lane("fn-signal-filtfilt")
def _(ml, X, yc, yr, Xh=None):
    """filtfilt (odd default pad, even with padlen 5, constant, none) and sosfiltfilt (odd, even, axis 0)."""
    x = _sig_x(X, "fx")
    b = [0.2, 0.3, 0.1]
    a = [1.0, -0.6, 0.2]
    sos = ml.signal.butter(4, 0.25, output="sos")
    return _functions_resident(ml, "signal.filtfilt", lambda p: dict(
        odd=_functions_d(ml.signal.filtfilt(b, a, p(x))),
        even=_functions_d(ml.signal.filtfilt(b, a, p(x), padtype="even", padlen=5)),
        const=_functions_d(ml.signal.filtfilt(b, a, p(x), padtype="constant")),
        nopad=_functions_d(ml.signal.filtfilt(b, a, p(x), padtype=None)),
        sos_odd=_functions_d(ml.signal.sosfiltfilt(sos, p(x))),
        sos_even=_functions_d(ml.signal.sosfiltfilt(sos, p(x), padtype="even")),
        sos_axis0=_functions_d(ml.signal.sosfiltfilt(sos, p(np.ascontiguousarray(x.T)), axis=0))), form="scalar")


@lane("fn-signal-resample")
def _(ml, X, yc, yr, Xh=None):
    """upfirdn up 3, down 2, up 3 down 2; resample_poly 3/2 (the Kaiser default FIR), 2/5 with a Hann window,
    4/3 with given taps, and the default axis 0."""
    x = _sig_x(X, "rx")
    h = [0.1, 0.25, 0.3, 0.25, 0.1]
    return _functions_resident(ml, "signal.resample_poly", lambda p: dict(
        up=_functions_d(ml.signal.upfirdn(h, p(x), up=3)),
        down=_functions_d(ml.signal.upfirdn(h, p(x), down=2)),
        both=_functions_d(ml.signal.upfirdn(h, p(x), up=3, down=2)),
        poly=_functions_d(ml.signal.resample_poly(p(x), 3, 2, axis=-1)),
        hann=_functions_d(ml.signal.resample_poly(p(x), 2, 5, axis=-1, window="hann")),
        taps=_functions_d(ml.signal.resample_poly(p(x), 4, 3, axis=-1, window=h)),
        axis0=_functions_d(ml.signal.resample_poly(p(np.ascontiguousarray(x.T)), 3, 2))), form="scalar")


@lane("fn-signal-design")
def _(ml, X, yc, yr, Xh=None):
    """get_window over every window family (periodic and symmetric, odd and even lengths), firwin (lowpass, a
    bandpass, a Kaiser width, a highpass with fs), butter / cheby1 / cheby2 in the ba, zpk and sos forms (low, high,
    bandpass, bandstop, an analog design), lfilter_zi and sosfilt_zi. Designs take no array input."""
    names = ("hann", "hamming", "blackman", "blackmanharris", "nuttall", "flattop", "bartlett", "triang", "parzen",
             "bohman", "barthann", "cosine", "boxcar", "lanczos", "tukey", ("kaiser", 8.0), ("gaussian", 2.5),
             ("general_gaussian", 1.5, 3.0), ("general_hamming", 0.6), ("tukey", 0.3), ("exponential", None, 2.0))
    s = ml.signal

    def windows():
        out = {}
        for i, w in enumerate(names):  # glue: the fixture's window names, a few dozen tiny calls
            out["w%02d" % i] = _functions_d(s.get_window(w, 16), s.get_window(w, 15, fftbins=False))
        return out

    return _functions_resident(ml, "signal.get_window", lambda p: dict(
        windows=windows(),
        firwin=_functions_d(s.firwin(31, 0.3)),
        firwin_bp=_functions_d(s.firwin(33, [0.2, 0.5], pass_zero=False, window="blackman")),
        firwin_kaiser=_functions_d(s.firwin(41, 0.25, width=0.1)),
        firwin_hp=_functions_d(s.firwin(21, 300.0, pass_zero="highpass", fs=1000.0)),
        butter_ba=_functions_d(s.butter(3, 0.4)),
        butter_sos=_functions_d(s.butter(4, [0.2, 0.45], btype="bandpass", output="sos")),
        cheby1_zpk=_functions_d(s.cheby1(5, 0.5, 0.3, output="zpk")),
        cheby1_hp=_functions_d(s.cheby1(4, 1.0, 120.0, btype="highpass", fs=1000.0)),
        cheby2_sos=_functions_d(s.cheby2(4, 40.0, [0.25, 0.4], btype="bandstop", output="sos")),
        cheby2_ba=_functions_d(s.cheby2(3, 30.0, 0.5)),
        analog=_functions_d(s.butter(3, 2.0, analog=True, output="zpk")),
        lfilter_zi=_functions_d(s.lfilter_zi([0.2, 0.3, 0.1], [1.0, -0.6, 0.2])),
        sosfilt_zi=_functions_d(s.sosfilt_zi(s.butter(4, 0.2, output="sos")))), form="scalar")


@lane("fn-signal-spectral")
def _(ml, X, yc, yr, Xh=None):
    """welch (hann segments of 16 with the default overlap; a linear detrend and the spectrum scaling; a Bluestein
    nfft of 21 and the two-sided spectrum; given window values; axis 0) and periodogram (boxcar, zero-padded, cropped,
    a named window): every kernel of the Welch sequence and both FFT pass forms (half size, Bluestein)."""
    x = _functions_mat(X, 3, 64, "fn-signal:spec")
    w = [0.2, 0.6, 1.0, 0.6, 0.2, 0.1, 0.4, 0.9]
    s = ml.signal
    return _functions_resident(ml, "signal.welch", lambda p: dict(
        welch=_functions_d(s.welch(p(x), fs=10.0, nperseg=16)),
        linear=_functions_d(s.welch(p(x), nperseg=16, noverlap=4, detrend="linear", scaling="spectrum")),
        twosided=_functions_d(s.welch(p(x), nperseg=12, nfft=21, return_onesided=False, detrend=False)),
        values=_functions_d(s.welch(p(x), window=w)),
        axis0=_functions_d(s.welch(p(np.ascontiguousarray(x.T)), nperseg=16, axis=0)),
        periodogram=_functions_d(s.periodogram(p(x))),
        padded=_functions_d(s.periodogram(p(x), nfft=80, window="hann")),
        cropped=_functions_d(s.periodogram(p(x), nfft=50))), form="scalar")


@lane("fn-signal-stft")
def _(ml, X, yc, yr, Xh=None):
    """stft (zero boundary, padded; an odd boundary unpadded and two-sided with a Bluestein nfft), istft of the
    first, spectrogram (the Tukey default, a linear detrend), csd (one-sided density and two-sided spectrum)."""
    x = _functions_mat(X, 2, 60, "fn-signal:stft")
    y = _functions_mat(X, 2, 60, "fn-signal:stft-y")
    s = ml.signal
    f, t, z = s.stft(x, nperseg=16)
    return _functions_resident(ml, "signal.stft", lambda p: dict(
        stft=_functions_d(s.stft(p(x), nperseg=16)),
        stft_odd=_functions_d(s.stft(p(x), nperseg=12, nfft=15, boundary="odd", padded=False, return_onesided=False,
                                     scaling="psd")),
        istft=_functions_d(s.istft(p(np.asarray(z)), nperseg=16)),
        spectrogram=_functions_d(s.spectrogram(p(x), nperseg=16)),
        spectrogram_lin=_functions_d(s.spectrogram(p(x), nperseg=20, detrend="linear", scaling="spectrum")),
        csd=_functions_d(s.csd(p(x), p(y), nperseg=16)),
        csd_two=_functions_d(s.csd(p(x), p(y), nperseg=16, return_onesided=False, scaling="spectrum"))),
        form="scalar")


@lane("fn-signal-wavelet")
def _(ml, X, yc, yr, Xh=None):
    """dwt / idwt (haar, db4 symmetric, sym3 periodic, db8 zero on an inner axis), wavedec / waverec (db2, three
    levels), a wavelet packet (db2, maxlevel 2: its nodes in frequency order and its reconstruction), cwt (morl and
    mexh over four scales), cusum (two lines)."""
    x = _functions_mat(X, 2, 48, "fn-signal:wave")
    s = ml.signal

    def packet():
        wp = s.WaveletPacket(x, "db2", maxlevel=2)
        # lane cov-nf-a (2026-12-01): the tree's digest_ before and after the read calls (it must not move), and
        # one node read by path (`wp[path]`)
        before = wp.digest_
        out = ([n.data for n in wp.get_level(2, "freq")], wp.reconstruct(), wp["ad"].data)
        return _functions_d(out, _sig_digest_words(wp, before))

    ca, cd = s.dwt(x, "db4")
    return _functions_resident(ml, "signal.dwt", lambda p: dict(
        haar=_functions_d(s.dwt(p(x), "haar")),
        db4=_functions_d(ca, cd),
        sym3=_functions_d(s.dwt(p(x), "sym3", mode="periodic")),
        db8=_functions_d(s.dwt(p(np.ascontiguousarray(x.T)), "db8", mode="zero", axis=0)),
        idwt=_functions_d(s.idwt(p(np.asarray(ca)), p(np.asarray(cd)), "db4")),
        wavedec=_functions_d(s.wavedec(p(x), "db2", level=3)),
        waverec=_functions_d(s.waverec(s.wavedec(x, "db2", level=3), "db2")),
        packet=packet(),
        cwt=_functions_d(s.cwt(p(x), [1.0, 2.0, 3.5, 6.0], "morl"), s.cwt(p(x), [1.5, 4.0], "mexh")),
        cusum=_functions_d(s.cusum(p(x), target=0.1, k=0.05))), form="scalar")


@lane("fn-signal-changepoint")
def _(ml, X, yc, yr, Xh=None):
    """Pelt (l2, a univariate and a two-feature signal) and online_changepoint_detection: CPU-only methods (their
    GPU side is n/a by declaration)."""
    base = _functions_mat(X, 1, 60, "fn-signal:cp")[0].astype(np.float64)
    step = np.where(np.arange(60) < 30, 0.0, 2.0)
    sig = base + step
    two = np.ascontiguousarray(np.stack([sig, base * 0.5 - step], axis=1))
    s = ml.signal

    def pelt_digest():
        # lane cov-nf-a (2026-12-01): a fitted Pelt's digest_, before and after predict (it must not move)
        m = s.Pelt(model="l2", min_size=2, jump=5).fit(sig)
        before = m.digest_
        return _functions_d(m.predict(pen=1.0), _sig_digest_words(m, before))
    return _functions_resident(ml, "signal.Pelt", lambda p: dict(
        pelt=_functions_d(s.Pelt(model="l2", min_size=2, jump=5).fit(sig).predict(pen=1.0)),
        pelt_digest=pelt_digest(),
        pelt2=_functions_d(s.Pelt(jump=3).fit_predict(two, 2.0)),
        bocpd=_functions_d(s.online_changepoint_detection(sig[:40], lam=50.0))), form="scalar")


_one_sided("fn-signal-changepoint", "gpu", "PELT and Bayesian online change points are CPU-only methods "
           "(sequential by nature; mojolearn.signal refuses device='gpu' for them)")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-signal-lfilter", "fn-signal-sos", "fn-signal-filtfilt", "fn-signal-resample",
            "fn-signal-design", "fn-signal-spectral", "fn-signal-stft",
            "fn-signal-wavelet", "fn-signal-changepoint")
