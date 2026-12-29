#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the signal family (`mojolearn.signal.*`: filters, designs, spectral densities, wavelets and
change points; lane oracle-G4, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/signal/ differ from what it would write (exit 1
when any does); with --write it rewrites them. The reference libraries are called here, offline, ONCE per
regeneration; nothing here is imported by a test or by the product.

References: scipy.signal (the version on each file's `reference` line) for the filters, designs and spectral
densities; PyWavelets (pywt, its version on the line) for dwt / idwt / wavedec / waverec / WaveletPacket / cwt.
Three have no library in the environment, and their reference is the documented algorithm transcribed below in
float64 numpy: `cusum` (Page's two-sided tabular CUSUM, the formula in the public docstring), `Pelt` (ruptures 1.1
`Pelt._seg` with CostL2, transcribed line for line and asserted equal to ruptures itself, which decides the
expectation) and `online_changepoint_detection`
(the bayesian_changepoint_detection package's online_changepoint_detection with constant_hazard(lam) and
StudentT(alpha, beta, kappa, mu), transcribed with scipy.stats.t.pdf: the package is not installed).

The fixture's words are this family's (the check checks/native_tests/oracle_signal.mojo maps them onto the door's
program words through the same typed functions the door calls, signal/sig_decide.mojo):
  geometry   OUTER, N, INNER: the signal is C order outer x N x inner, the filtered axis the middle one; input
             slot 0 is the signal (float32 words) unless the op says otherwise
  filters    PADTYPE 0 None, 1 odd, 2 even, 3 constant; PADLEN -1 for None; HAS_ZI 0 / 1; NSEC the sections;
             UP, DOWN; GIVEN_FIR 1 when resample_poly's window is the FIR itself (an in64 slot)
  windows    WIN the window's code (signal/windows.mojo WIN_*, used as is), WCOUNT its parameter count, floats
             P0, P1; WIN_VALUES 1 when the window is given as values (an in64 slot); SYM 1 for a symmetric window
  designs    NUMTAPS, PASS_ZERO, SCALE, HAS_WIDTH + float WIDTH, float FS (HAS_FS); FTYPE 0 butter, 1 cheby1,
             2 cheby2; ORDER; BTYPE 0 low, 1 high, 2 bandpass, 3 bandstop; ANALOG; FORM 0 zpk, 1 ba, 2 sos; RP, RS
  spectral   NPERSEG / NOVERLAP / NFFT (-1 for None), DETREND 0 none, 1 constant, 2 linear; ONESIDED; DENSITY
             (1 density / psd, 0 spectrum); BOUNDARY (stft: 0 None, 1 odd, 2 even, 3 constant, 4 zeros; istft:
             0 / 1); PADDED; NFREQ, NSEG (istft's input, complex pairs)
  wavelets   WAVELET the wavelet's code (`wave_code`; haar 1, dbK K; sym2 = db2, sym3 = db3 in PyWavelets); MODE 0 zero,
             1 constant, 2 symmetric, 3 reflect, 4 periodic, 5 antisymmetric; LEVEL / MAXLEVEL (-1 for None);
             HAS_A / HAS_D (idwt); COEFS the number of coefficient slots (waverec); KIND 1 morl, 2 mexh; PERIOD
  changes    floats TARGET, K (cusum); MIN_SIZE, JUMP, float PEN, D (Pelt, float64 samples n x D); floats LAM,
             ALPHA, BETA, KAPPA, MU (online_changepoint_detection, float64 samples)
Inputs: the signal as float32 words (the door admits it as float32), coefficients, windows, scales and the change
point samples as float64 (the door reads them as float64). Outputs are compared as float64.

TOLERANCES. A filter rounds its float64 coefficients once to float32 and runs in float32 (the documented contract:
"agree with scipy.signal to float32 rounding"). Each filter case's band is therefore (a) four times the change SciPy
itself shows when the coefficients are rounded to float32, plus (b) a float32 accumulation bound,
32 eps32 max|x| G, G the l1 norm of the filter's impulse response (for a recursive filter the gain the rounding of
each step is carried through), squared for the two passes of filtfilt. The designs are float64 on both sides.
"""
import math
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import importlib.metadata
import ruptures as rpt
import pywt
import scipy
import scipy.signal as ss
import scipy.stats as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "signal"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal.py --write"
SCIPY = f"scipy {scipy.__version__}"
PYWT = f"PyWavelets {pywt.__version__}"
EPS32 = float(np.finfo(np.float32).eps)

# signal/windows.mojo WIN_* (the check hands the word to WinSpec as is)
WIN = {"boxcar": 1, "triang": 2, "parzen": 3, "bohman": 4, "blackman": 5, "nuttall": 6, "blackmanharris": 7,
       "flattop": 8, "bartlett": 9, "hann": 10, "barthann": 11, "hamming": 12, "cosine": 13, "kaiser": 14,
       "gaussian": 15, "general_gaussian": 16, "tukey": 17, "exponential": 18, "lanczos": 19, "general_hamming": 20}
PAD = {None: 0, "odd": 1, "even": 2, "constant": 3}
BOUND = {None: 0, "odd": 1, "even": 2, "constant": 3, "zeros": 4}
DETREND = {False: 0, "constant": 1, "linear": 2}
FTYPE = {"butter": 0, "cheby1": 1, "cheby2": 2}
BTYPE = {"low": 0, "high": 1, "bandpass": 2, "bandstop": 3}
FORM = {"zpk": 0, "ba": 1, "sos": 2}
MODE = {"zero": 0, "constant": 1, "symmetric": 2, "reflect": 3, "periodic": 4, "antisymmetric": 5}
WAVE = {"haar": 1, "db1": 1, "db2": 2, "db3": 3, "db4": 4, "db6": 6, "db8": 8, "sym2": 2, "sym3": 3}


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn.signal." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def signal_words(c, x, axis=-1):
    """The signal's words and geometry: x C order, the filtered axis `axis`."""
    x = np.asarray(x, dtype=np.float32)
    axis = axis % x.ndim
    outer = int(np.prod(x.shape[:axis], dtype=np.int64))
    inner = int(np.prod(x.shape[axis + 1:], dtype=np.int64))
    c.word("OUTER", outer).word("N", x.shape[axis]).word("INNER", inner)
    c.input(x, 0)
    return c


def window_words(c, window):
    """A window given by name / (name, params) / beta as WIN, WCOUNT, P0, P1."""
    if isinstance(window, str):
        name, params = window, ()
    elif isinstance(window, tuple):
        name, params = window[0], window[1:]
    else:
        name, params = "kaiser", (float(window),)
    c.word("WIN", WIN[name]).word("WCOUNT", len(params))
    c.float("P0", params[0] if len(params) > 0 else 0.0).float("P1", params[1] if len(params) > 1 else 0.0)
    return c


def impulse_l1(b, a, n=8192):
    """sum |h_k| of the filter's impulse response (float64), the gain of a perturbation carried through it."""
    imp = np.zeros(n)
    imp[0] = 1.0
    return float(np.sum(np.abs(ss.lfilter(b, a, imp))))


def sos_l1(sos, n=8192):
    imp = np.zeros(n)
    imp[0] = 1.0
    return float(np.sum(np.abs(ss.sosfilt(sos, imp))))


def rounded(v):
    return np.asarray(v, dtype=np.float32).astype(np.float64)


def band(want, want_rounded, xmax, gain, passes=1):
    """atol of a float32 filter (module note): the coefficient rounding's effect, four times, plus the float32
    accumulation bound, 32 eps32 max|x| G^passes."""
    coef = float(np.max(np.abs(np.asarray(want) - np.asarray(want_rounded)))) if np.size(want) else 0.0
    return 4.0 * coef + 32.0 * EPS32 * max(xmax, 1e-30) * gain ** passes


FILTER_WHY = ("float32 filtering of float32-rounded coefficients against SciPy's float64 filter of the same float32"
              " signal: atol = 4 x SciPy's own change when the coefficients are rounded to float32 + 32 eps32 max|x|"
              " x the l1 norm of the impulse response (squared for two passes)")


# ---------------------------------------------------------------------------------------------------- filters


def gen_lfilter():
    fix = fx("lfilter", f"{SCIPY} scipy.signal.lfilter(b, a, x, axis, zi)", "mojolearn.signal.lfilter(b, a, x, axis,"
             " zi)")
    r = rng("lfilter")
    b4, a4 = ss.butter(4, 0.2)
    b2, a2 = ss.cheby1(2, 1.0, [0.2, 0.5], btype="bandpass")
    rows = [("fir_lines", r.normal(size=5), [1.0], (3, 200), -1, False),
            ("fir_axis0", r.normal(size=9), [2.0], (150, 4), 0, False),
            ("iir_butter4", b4, a4, (2, 300), -1, False),
            ("iir_unnormalized_a0", 3.0 * b4, 3.0 * a4, (1, 120), -1, False),
            ("iir_cheby_band_zi", b2, a2, (3, 160), -1, True),
            ("iir_b_longer_than_a", [0.3, 0.2, 0.1, 0.05, 0.02], [1.0, -0.5], (2, 100), -1, True),
            ("iir_a_longer_than_b", [0.5], [1.0, -0.6, 0.25], (2, 100), -1, True),
            ("fir_zi", [0.25, 0.5, 0.25], [1.0], (2, 50), -1, True),
            ("one_sample", [0.5, 0.5], [1.0, -0.2], (1, 1), -1, False),
            ("large_scale", b4, a4, (1, 80), -1, False)]
    for name, b, a, shape, axis, use_zi in rows:
        x = r.normal(size=shape)
        if name == "large_scale":
            x = x * 1e15
        x = f32(x)
        b = np.asarray(b, float)
        a = np.asarray(a, float)
        c = fix.case(name).op("SIG_LFILTER")
        signal_words(c, x, axis)
        c.input64(b, 0).input64(a, 0)
        nstate = max(len(a), len(b)) - 1
        zi = None
        if use_zi:
            zshape = list(x.shape)
            zshape[axis] = nstate
            zi = f32(r.normal(size=zshape))
            c.word("HAS_ZI", 1).input(zi, 0)
        else:
            c.word("HAS_ZI", 0)
        res = ss.lfilter(b, a, x, axis=axis, zi=zi)
        b32, a32 = rounded(b / a[0]), rounded(a / a[0])
        res32 = ss.lfilter(b32, a32, x, axis=axis, zi=zi)
        gain = float(np.sum(np.abs(b / a[0]))) * impulse_l1([1.0], a / a[0])
        xmax = float(np.max(np.abs(x))) + (float(np.max(np.abs(zi))) if zi is not None else 0.0)
        if use_zi:
            y, zf = res
            y32, zf32 = res32
            c.output(y, 1, 1e-6, band(y, y32, xmax, gain)).output(zf, 1, 1e-6, band(zf, zf32, xmax, gain))
        else:
            c.output(res, 1, 1e-6, band(res, res32, xmax, gain))
        c.why(FILTER_WHY)
    return fix


def gen_sosfilt():
    fix = fx("sosfilt", f"{SCIPY} scipy.signal.sosfilt(sos, x, axis, zi)", "mojolearn.signal.sosfilt(sos, x, axis, zi)")
    r = rng("sosfilt")
    rows = [("butter8_low", ss.butter(8, 0.1, output="sos"), (2, 400), -1, False),
            ("cheby2_band", ss.cheby2(4, 40, [0.1, 0.4], btype="bandpass", output="sos"), (3, 300), -1, False),
            ("axis0_zi", ss.butter(4, 0.3, btype="high", output="sos"), (120, 3), 0, True),
            ("one_section_zi", ss.butter(2, 0.25, output="sos"), (2, 90), -1, True),
            ("one_sample", ss.butter(4, 0.4, output="sos"), (3, 1), -1, False)]
    for name, sos, shape, axis, use_zi in rows:
        x = f32(r.normal(size=shape))
        nsec = sos.shape[0]
        c = fix.case(name).op("SIG_SOSFILT")
        signal_words(c, x, axis)
        c.word("NSEC", nsec).input64(sos, 0)
        zi = None
        if use_zi:
            zshape = [nsec] + list(x.shape)
            zshape[1 + axis % x.ndim] = 2
            zi = f32(r.normal(size=zshape))
            c.word("HAS_ZI", 1).input(zi, 0)
        else:
            c.word("HAS_ZI", 0)
        res = ss.sosfilt(sos, x, axis=axis, zi=zi)
        res32 = ss.sosfilt(rounded(sos), x, axis=axis, zi=zi)
        gain = 1.0
        for s in range(nsec):
            gain *= float(np.sum(np.abs(sos[s, :3]))) * impulse_l1([1.0], sos[s, 3:])
        xmax = float(np.max(np.abs(x))) + (float(np.max(np.abs(zi))) if zi is not None else 0.0)
        if use_zi:
            c.output(res[0], 1, 1e-6, band(res[0], res32[0], xmax, gain))
            c.output(res[1], 1, 1e-6, band(res[1], res32[1], xmax, gain))
        else:
            c.output(res, 1, 1e-6, band(res, res32, xmax, gain))
        c.why(FILTER_WHY)
    return fix


def gen_filtfilt():
    fix = fx("filtfilt", f"{SCIPY} scipy.signal.filtfilt(b, a, x, axis, padtype, padlen, method='pad')",
             "mojolearn.signal.filtfilt(b, a, x, axis, padtype, padlen)")
    r = rng("filtfilt")
    b4, a4 = ss.butter(4, 0.2)
    b3, a3 = ss.butter(3, [0.1, 0.4], btype="bandpass")
    rows = [("odd_default", b4, a4, (2, 300), -1, "odd", None),
            ("even_padlen", b4, a4, (2, 120), -1, "even", 20),
            ("constant_axis0", b3, a3, (200, 3), 0, "constant", None),
            ("no_pad", b4, a4, (1, 100), -1, None, None),
            ("fir", np.ones(5) / 5.0, [1.0], (3, 60), -1, "odd", None),
            ("padlen_zero", b4, a4, (1, 40), -1, "odd", 0)]
    for name, b, a, shape, axis, padtype, padlen in rows:
        x = f32(r.normal(size=shape))
        b = np.asarray(b, float)
        a = np.asarray(a, float)
        c = fix.case(name).op("SIG_FILTFILT")
        signal_words(c, x, axis)
        c.input64(b, 0).input64(a, 0).word("PADTYPE", PAD[padtype]).word("PADLEN", -1 if padlen is None else padlen)
        y = ss.filtfilt(b, a, x, axis=axis, padtype=padtype, padlen=padlen)
        y32 = ss.filtfilt(rounded(b), rounded(a), x, axis=axis, padtype=padtype, padlen=padlen)
        gain = float(np.sum(np.abs(b))) * impulse_l1([1.0], a)
        c.output(y, 1, 1e-6, band(y, y32, float(np.max(np.abs(x))), gain, passes=2)).why(FILTER_WHY)
    # padlen too long: scipy's refusal
    x = f32(r.normal(size=(1, 15)))
    c = fix.case("padlen_too_long").op("SIG_FILTFILT")
    signal_words(c, x, -1)
    c.input64(b4, 0).input64(a4, 0).word("PADTYPE", 1).word("PADLEN", -1)
    try:
        ss.filtfilt(b4, a4, x)
        raise AssertionError("SciPy answered a too-short signal")
    except ValueError as e:
        assert "must be greater than padlen" in str(e)
    c.refuse("must be greater than padlen")
    return fix


def gen_sosfiltfilt():
    fix = fx("sosfiltfilt", f"{SCIPY} scipy.signal.sosfiltfilt(sos, x, axis, padtype, padlen)",
             "mojolearn.signal.sosfiltfilt(sos, x, axis, padtype, padlen)")
    r = rng("sosfiltfilt")
    rows = [("butter6_odd", ss.butter(6, 0.15, output="sos"), (2, 300), -1, "odd", None),
            ("cheby1_band_even", ss.cheby1(3, 0.5, [0.1, 0.3], btype="bandpass", output="sos"), (2, 250), -1, "even",
             None),
            ("axis0_constant_padlen", ss.butter(4, 0.3, output="sos"), (150, 2), 0, "constant", 30),
            ("no_pad", ss.butter(2, 0.3, output="sos"), (1, 64), -1, None, None)]
    for name, sos, shape, axis, padtype, padlen in rows:
        x = f32(r.normal(size=shape))
        c = fix.case(name).op("SIG_SOSFILTFILT")
        signal_words(c, x, axis)
        c.word("NSEC", sos.shape[0]).input64(sos, 0).word("PADTYPE", PAD[padtype])
        c.word("PADLEN", -1 if padlen is None else padlen)
        y = ss.sosfiltfilt(sos, x, axis=axis, padtype=padtype, padlen=padlen)
        y32 = ss.sosfiltfilt(rounded(sos), x, axis=axis, padtype=padtype, padlen=padlen)
        c.output(y, 1, 1e-6, band(y, y32, float(np.max(np.abs(x))), sos_l1(sos), passes=2)).why(FILTER_WHY)
    return fix


def gen_upfirdn():
    fix = fx("upfirdn", f"{SCIPY} scipy.signal.upfirdn(h, x, up, down, axis, mode='constant', cval=0)",
             "mojolearn.signal.upfirdn(h, x, up, down, axis)")
    r = rng("upfirdn")
    rows = [("up3_down2", r.normal(size=11), 3, 2, (2, 50), -1),
            ("down3", r.normal(size=7), 1, 3, (3, 40), -1),
            ("up4", [1.0, 0.5, 0.25], 4, 1, (2, 15), -1),
            ("axis0", r.normal(size=6), 2, 5, (60, 3), 0),
            ("identity", [1.0], 1, 1, (1, 10), -1),
            ("long_filter_short_signal", r.normal(size=25), 2, 3, (1, 4), -1)]
    for name, h, up, down, shape, axis in rows:
        x = f32(r.normal(size=shape))
        h = np.asarray(h, float)
        c = fix.case(name).op("SIG_UPFIRDN")
        signal_words(c, x, axis)
        c.input64(h, 0).word("UP", up).word("DOWN", down)
        y = ss.upfirdn(h, x, up, down, axis=axis)
        y32 = ss.upfirdn(rounded(h), x, up, down, axis=axis)
        c.output(y, 1, 1e-6, band(y, y32, float(np.max(np.abs(x))), float(np.sum(np.abs(h))))).why(FILTER_WHY)
    return fix


def gen_resample_poly():
    fix = fx("resample_poly", f"{SCIPY} scipy.signal.resample_poly(x, up, down, axis, window, padtype='constant')",
             "mojolearn.signal.resample_poly(x, up, down, axis, window)")
    r = rng("resample_poly")
    rows = [("up3_down2_default", 3, 2, (100, 2), 0, ("kaiser", 5.0)),
            ("down4_axis_last", 1, 4, (2, 200), -1, ("kaiser", 5.0)),
            ("gcd_reduced", 6, 4, (80,), 0, ("kaiser", 5.0)),
            ("hamming_window", 2, 3, (90,), 0, "hamming"),
            ("given_fir", 2, 1, (50,), 0, np.array([0.1, 0.3, 0.5, 0.3, 0.1])),
            ("identity", 2, 2, (30,), 0, ("kaiser", 5.0))]
    for name, up, down, shape, axis, window in rows:
        x = f32(r.normal(size=shape))
        c = fix.case(name).op("SIG_RESAMPLE_POLY")
        signal_words(c, x, axis)
        c.word("UP", up).word("DOWN", down)
        if isinstance(window, np.ndarray):
            c.word("GIVEN_FIR", 1).input64(window, 0)
            window_words(c, "boxcar")
            win_ref = window
            h_sum = float(np.sum(np.abs(window))) * up
        else:
            c.word("GIVEN_FIR", 0)
            window_words(c, window)
            win_ref = window
            g = math.gcd(up, down)
            u, d = up // g, down // g
            h_sum = 1.0 if u == d else float(np.sum(np.abs(ss.firwin(2 * 10 * max(u, d) + 1, 1.0 / max(u, d),
                                                                      window=window)))) * u
        y = ss.resample_poly(x.astype(np.float64), up, down, axis=axis, window=win_ref)
        c.output(y, 1, 1e-6, 32.0 * EPS32 * float(np.max(np.abs(x))) * h_sum + 1e-6 * float(np.max(np.abs(y))))
        c.why("float32 polyphase filtering with the FIR designed in float64 and rounded once to float32, against"
              " SciPy's float64 resample_poly of the float32 signal: atol = 32 eps32 max|x| sum|h| + 1e-6 max|y| (the"
              " taps' float32 rounding), rtol 1e-6")
    return fix


# ---------------------------------------------------------------------------------------------------- designs

DESIGN_WHY = "float64 on both sides (closed forms over pinned sin / cos): rtol 1e-12, atol 1e-14"


def gen_get_window():
    fix = fx("get_window", f"{SCIPY} scipy.signal.get_window(window, Nx, fftbins)",
             "mojolearn.signal.get_window(window, Nx, fftbins)")
    rows = [("hann", 16), ("hamming", 17), ("blackman", 12), ("boxcar", 5), ("triang", 7), ("triang", 8),
            ("bartlett", 9), ("parzen", 11), ("bohman", 10), ("nuttall", 13), ("blackmanharris", 14),
            ("flattop", 15), ("barthann", 9), ("cosine", 8), (("kaiser", 8.6), 21), (8.6, 20), (("gaussian", 2.5), 15),
            (("general_gaussian", 1.5, 3.0), 16), (("tukey", 0.25), 32), (("tukey", 0.0), 8), (("tukey", 1.0), 8),
            (("exponential", None, 3.0), 12), ("lanczos", 13), (("general_hamming", 0.7), 10), ("hann", 1),
            ("hann", 2)]
    for k, (window, nx) in enumerate(rows):
        for fftbins in (True, False):
            name = (window if isinstance(window, str) else (window[0] if isinstance(window, tuple) else "beta"))
            c = fix.case(f"{k}_{name}_{nx}_{'periodic' if fftbins else 'symmetric'}").op("SIG_GET_WINDOW")
            if isinstance(window, tuple) and window[0] == "exponential":
                c.word("WIN", WIN["exponential"]).word("WCOUNT", 2).word("CENTER_NONE", 1).float("P0", 0.0)
                c.float("P1", window[2])
            else:
                window_words(c, window)
            c.word("NX", nx).word("SYM", 0 if fftbins else 1)
            c.output(ss.get_window(window, nx, fftbins=fftbins), 1, 1e-12, 1e-14).why(DESIGN_WHY)
    return fix


def gen_firwin():
    fix = fx("firwin", f"{SCIPY} scipy.signal.firwin(numtaps, cutoff, width, window, pass_zero, scale, fs)",
             "mojolearn.signal.firwin(numtaps, cutoff, width=, window=, pass_zero=, scale=, fs=)")
    rows = [("lowpass", 31, [0.3], None, "hamming", True, True, None),
            ("highpass_odd", 33, [0.4], None, "hann", False, True, None),
            ("bandpass", 41, [0.2, 0.5], None, "blackman", False, True, None),
            ("bandstop", 45, [0.25, 0.6], None, "hamming", True, True, None),
            ("multiband", 51, [0.1, 0.3, 0.6], None, "hamming", True, True, None),
            ("kaiser_width", 61, [0.3], 0.1, "hamming", True, True, None),
            ("fs_given", 25, [100.0], None, "hamming", True, True, 1000.0),
            ("noscale", 21, [0.3], None, "hamming", True, False, None),
            ("bandpass_noscale_fs", 31, [50.0, 150.0], None, ("kaiser", 6.0), False, False, 500.0),
            ("even_lowpass", 20, [0.3], None, "hamming", True, True, None)]
    for name, numtaps, cutoff, width, window, pass_zero, scale, fs in rows:
        c = fix.case(name).op("SIG_FIRWIN").word("NUMTAPS", numtaps).input64(cutoff, 0)
        c.word("HAS_WIDTH", int(width is not None)).float("WIDTH", width or 0.0)
        window_words(c, window)
        c.word("PASS_ZERO", int(pass_zero)).word("SCALE", int(scale)).word("HAS_FS", int(fs is not None))
        c.float("FS", fs or 2.0)
        h = ss.firwin(numtaps, cutoff, width=width, window=window, pass_zero=pass_zero, scale=scale, fs=fs)
        c.output(h, 1, 1e-12, 1e-14).why(DESIGN_WHY)
    c = fix.case("highpass_even_refused").op("SIG_FIRWIN").word("NUMTAPS", 20).input64([0.3], 0)
    c.word("HAS_WIDTH", 0).float("WIDTH", 0.0)
    window_words(c, "hamming")
    c.word("PASS_ZERO", 0).word("SCALE", 1).word("HAS_FS", 0).float("FS", 2.0)
    try:
        ss.firwin(20, 0.3, pass_zero=False)
        raise AssertionError("SciPy answered an even highpass")
    except ValueError as e:
        assert "even" in str(e)
    c.refuse("even")
    return fix


IIR_WHY = ("float64 on both sides; the poles come from different root computations (Mojolearn's closed forms,"
           " SciPy's buttap / cheb1ap / cheb2ap through bilinear_zpk): b and a within rtol 1e-9 + 1e-12 max|coef|,"
           " sos within rtol 1e-8 + 1e-10")


def iir_fixture(kind):
    fn = getattr(ss, kind)
    fix = fx(kind, f"{SCIPY} scipy.signal.{kind}(N, {'rp, ' if kind == 'cheby1' else ''}"
             f"{'rs, ' if kind == 'cheby2' else ''}Wn, btype, analog, output, fs)",
             f"mojolearn.signal.{kind}(...)")
    rows = [("low4_ba", 4, [0.2], "low", False, "ba", None),
            ("high5_ba", 5, [0.35], "high", False, "ba", None),
            ("band3_ba", 3, [0.2, 0.5], "bandpass", False, "ba", None),
            ("stop2_ba", 2, [0.15, 0.4], "bandstop", False, "ba", None),
            ("low8_sos", 8, [0.1], "low", False, "sos", None),
            ("band4_sos", 4, [0.1, 0.3], "bandpass", False, "sos", None),
            ("high3_sos_fs", 3, [120.0], "high", False, "sos", 1000.0),
            ("analog_low3_ba", 3, [2.0], "low", True, "ba", None),
            ("order1_ba", 1, [0.5], "low", False, "ba", None)]
    for name, order, wn, btype, analog, output, fs in rows:
        args = [order]
        if kind == "cheby1":
            args.append(1.0)
        if kind == "cheby2":
            args.append(40.0)
        res = fn(*args, wn if len(wn) > 1 else wn[0], btype=btype, analog=analog, output=output, fs=fs)
        c = fix.case(name).op("SIG_IIR").word("FTYPE", FTYPE[kind]).word("ORDER", order).input64(wn, 0)
        c.float("RP", 1.0 if kind == "cheby1" else 0.0).float("RS", 40.0 if kind == "cheby2" else 0.0)
        c.word("BTYPE", BTYPE[btype]).word("ANALOG", int(analog)).word("FORM", FORM[output])
        c.word("HAS_FS", int(fs is not None)).float("FS", fs or 0.0)
        if output == "ba":
            b, a = res
            c.output(b, 1, 1e-9, 1e-12 * float(np.max(np.abs(b)))).output(a, 1, 1e-9, 1e-12 * float(np.max(np.abs(a))))
        else:
            c.output(res, 1, 1e-8, 1e-10)
        c.why(IIR_WHY)
    return fix


def gen_butter():
    return iir_fixture("butter")


def gen_cheby1():
    return iir_fixture("cheby1")


def gen_cheby2():
    return iir_fixture("cheby2")


def gen_lfilter_zi():
    fix = fx("lfilter_zi", f"{SCIPY} scipy.signal.lfilter_zi(b, a)", "mojolearn.signal.lfilter_zi(b, a)")
    b4, a4 = ss.butter(4, 0.2)
    rows = [("butter4", b4, a4), ("unnormalized", 2 * b4, 2 * a4), ("fir", [0.2, 0.3, 0.5], [1.0]),
            ("b_short", [0.5], [1.0, -0.5, 0.1]), ("cheby_band", *ss.cheby1(3, 1.0, [0.2, 0.4], btype="bandpass"))]
    for name, b, a in rows:
        c = fix.case(name).op("SIG_LFILTER_ZI").input64(b, 0).input64(a, 0)
        c.output(ss.lfilter_zi(b, a), 1, 1e-10, 1e-12).why("float64 on both sides (SciPy solves the companion system,"
                                                            " Mojolearn its closed recurrence): rtol 1e-10, atol 1e-12")
    return fix


def gen_sosfilt_zi():
    fix = fx("sosfilt_zi", f"{SCIPY} scipy.signal.sosfilt_zi(sos)", "mojolearn.signal.sosfilt_zi(sos)")
    for name, sos in (("butter4", ss.butter(4, 0.2, output="sos")),
                      ("cheby2_band", ss.cheby2(3, 30, [0.2, 0.5], btype="bandpass", output="sos")),
                      ("one_section", ss.butter(2, 0.4, output="sos"))):
        c = fix.case(name).op("SIG_SOSFILT_ZI").word("NSEC", sos.shape[0]).input64(sos, 0)
        c.output(ss.sosfilt_zi(sos), 1, 1e-10, 1e-12).why("float64 on both sides: rtol 1e-10, atol 1e-12")
    return fix


# ---------------------------------------------------------------------------------------------------- spectral

SPEC_WHY = ("float32 segments, window and FFT against SciPy's float64 on the same float32 signal: rtol 1e-4 and atol"
            " 64 eps32 log2(nfft) max|P| (a bin's error is relative to the strongest bin)")


def spec_tol(p, nfft):
    return 64.0 * EPS32 * max(1.0, math.log2(nfft)) * float(np.max(np.abs(p)))


def seg_words(c, window, nperseg, noverlap, nfft, detrend, onesided, density, fs):
    if isinstance(window, np.ndarray):
        c.word("WIN_VALUES", 1).input64(window, 0)
        window_words(c, "boxcar")
    else:
        c.word("WIN_VALUES", 0)
        window_words(c, window)
    c.word("NPERSEG", -1 if nperseg is None else nperseg).word("NOVERLAP", -1 if noverlap is None else noverlap)
    c.word("NFFT", -1 if nfft is None else nfft).word("DETREND", DETREND[detrend]).word("ONESIDED", int(onesided))
    c.word("DENSITY", int(density)).float("FS", fs)
    return c


def gen_welch():
    fix = fx("welch", f"{SCIPY} scipy.signal.welch(x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided,"
             " scaling, axis, average='mean')", "mojolearn.signal.welch(...)")
    r = rng("welch")
    rows = [("defaults", (2, 1000), -1, 1.0, "hann", None, None, None, "constant", True, "density"),
            ("short_signal_nperseg", (1, 100), -1, 10.0, "hann", None, None, None, "constant", True, "density"),
            ("spectrum_linear", (3, 600), -1, 2.0, "hamming", 128, 32, 256, "linear", True, "spectrum"),
            ("twosided_none", (1, 512), -1, 1.0, ("tukey", 0.3), 64, 16, None, False, False, "density"),
            ("axis0", (400, 2), 0, 1.0, "blackman", 100, None, None, "constant", True, "density"),
            ("window_values", (1, 300), -1, 1.0, np.hanning(50), None, 10, 64, "constant", True, "density"),
            ("odd_nfft", (1, 300), -1, 1.0, "hann", 63, None, 63, "constant", True, "density")]
    for name, shape, axis, fs, window, nperseg, noverlap, nfft, detrend, onesided, scaling in rows:
        x = f32(r.normal(size=shape) + 0.3)
        c = fix.case(name).op("SIG_WELCH")
        signal_words(c, x, axis)
        seg_words(c, window, nperseg, noverlap, nfft, detrend, onesided, scaling == "density", fs)
        f, p = ss.welch(x, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend=detrend,
                        return_onesided=onesided, scaling=scaling, axis=axis)
        c.output(p, 1, 1e-4, spec_tol(p, nfft or nperseg or min(256, shape[axis]))).why(SPEC_WHY)
    return fix


def gen_periodogram():
    fix = fx("periodogram", f"{SCIPY} scipy.signal.periodogram(x, fs, window, nfft, detrend, return_onesided, scaling,"
             " axis)", "mojolearn.signal.periodogram(...)")
    r = rng("periodogram")
    rows = [("defaults", (2, 256), -1, 1.0, "boxcar", None, "constant", True, "density"),
            ("hann_spectrum", (1, 200), -1, 100.0, "hann", None, "constant", True, "spectrum"),
            ("nfft_longer", (1, 100), -1, 1.0, "boxcar", 128, "linear", True, "density"),
            ("nfft_shorter", (2, 100), -1, 1.0, "boxcar", 64, "constant", True, "density"),
            ("twosided_axis0", (64, 2), 0, 1.0, "hamming", None, False, False, "density"),
            ("odd_length", (1, 99), -1, 1.0, "boxcar", None, "constant", True, "density")]
    for name, shape, axis, fs, window, nfft, detrend, onesided, scaling in rows:
        x = f32(r.normal(size=shape) + 0.5)
        c = fix.case(name).op("SIG_PERIODOGRAM")
        signal_words(c, x, axis)
        seg_words(c, window, None, None, nfft, detrend, onesided, scaling == "density", fs)
        f, p = ss.periodogram(x, fs=fs, window=window, nfft=nfft, detrend=detrend, return_onesided=onesided,
                              scaling=scaling, axis=axis)
        c.output(p, 1, 1e-4, spec_tol(p, nfft or shape[axis])).why(SPEC_WHY)
    return fix


def interleave(z):
    z = np.asarray(z)
    out = np.empty(z.shape + (2,))
    out[..., 0] = z.real
    out[..., 1] = z.imag
    return out


def gen_stft():
    fix = fx("stft", f"{SCIPY} scipy.signal.stft(x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided,"
             " boundary, padded, axis, scaling)", "mojolearn.signal.stft(...)")
    r = rng("stft")
    rows = [("defaults_short", (1, 300), -1, 1.0, "hann", 64, None, None, False, True, "zeros", True, "spectrum"),
            ("psd_even", (2, 200), -1, 8.0, "hamming", 50, 25, 64, False, True, "even", True, "psd"),
            ("odd_not_padded", (1, 150), -1, 1.0, "hann", 40, 10, None, False, True, "odd", False, "spectrum"),
            ("no_boundary_detrend", (1, 160), -1, 1.0, "hann", 32, None, None, "constant", True, None, False,
             "spectrum"),
            ("twosided", (1, 100), -1, 1.0, "hann", 32, None, None, False, False, "zeros", True, "spectrum"),
            ("axis0_constant", (120, 2), 0, 1.0, "blackman", 30, None, None, False, True, "constant", True, "spectrum")]
    for name, shape, axis, fs, window, nperseg, noverlap, nfft, detrend, onesided, boundary, padded, scaling in rows:
        x = f32(r.normal(size=shape))
        c = fix.case(name).op("SIG_STFT")
        signal_words(c, x, axis)
        seg_words(c, window, nperseg, noverlap, nfft, detrend, onesided, scaling == "psd", fs)
        c.word("BOUNDARY", BOUND[boundary]).word("PADDED", int(padded))
        f, t, z = ss.stft(x, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend=detrend,
                          return_onesided=onesided, boundary=boundary, padded=padded, axis=axis, scaling=scaling)
        zz = interleave(z)
        c.output(zz, 1, 1e-4, spec_tol(zz, nfft or nperseg)).why(SPEC_WHY + "; complex values as (re, im) pairs")
    return fix


def gen_spectrogram():
    fix = fx("spectrogram", f"{SCIPY} scipy.signal.spectrogram(x, fs, window, nperseg, noverlap, nfft, detrend,"
             " return_onesided, scaling, axis, mode='psd')", "mojolearn.signal.spectrogram(...)")
    r = rng("spectrogram")
    rows = [("defaults", (1, 1200), -1, 1.0, ("tukey", 0.25), None, None, None, "constant", True, "density"),
            ("hann_spectrum", (2, 400), -1, 50.0, "hann", 64, 32, 128, "linear", True, "spectrum"),
            ("twosided_axis0", (300, 2), 0, 1.0, "hamming", 50, None, None, False, False, "density")]
    for name, shape, axis, fs, window, nperseg, noverlap, nfft, detrend, onesided, scaling in rows:
        x = f32(r.normal(size=shape) + 0.2)
        c = fix.case(name).op("SIG_SPECTROGRAM")
        signal_words(c, x, axis)
        seg_words(c, window, nperseg, noverlap, nfft, detrend, onesided, scaling == "density", fs)
        f, t, s = ss.spectrogram(x, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap, nfft=nfft,
                                 detrend=detrend, return_onesided=onesided, scaling=scaling, axis=axis, mode="psd")
        c.output(s, 1, 1e-4, spec_tol(s, nfft or nperseg or 256)).why(SPEC_WHY)
    return fix


def gen_csd():
    fix = fx("csd", f"{SCIPY} scipy.signal.csd(x, y, fs, window, nperseg, noverlap, nfft, detrend, return_onesided,"
             " scaling, axis, average='mean')", "mojolearn.signal.csd(...)")
    r = rng("csd")
    rows = [("defaults", (2, 700), -1, 1.0, "hann", None, None, None, "constant", True, "density"),
            ("spectrum_twosided", (1, 400), -1, 4.0, "hamming", 64, 16, 128, "linear", False, "spectrum"),
            ("axis0", (300, 2), 0, 1.0, "hann", 60, None, None, False, True, "density")]
    for name, shape, axis, fs, window, nperseg, noverlap, nfft, detrend, onesided, scaling in rows:
        x = f32(r.normal(size=shape))
        y = f32(0.6 * x + 0.4 * r.normal(size=shape))
        c = fix.case(name).op("SIG_CSD")
        signal_words(c, x, axis)
        c.input(y, 0)
        seg_words(c, window, nperseg, noverlap, nfft, detrend, onesided, scaling == "density", fs)
        f, p = ss.csd(x, y, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend=detrend,
                      return_onesided=onesided, scaling=scaling, axis=axis)
        pp = interleave(p)
        c.output(pp, 1, 1e-4, spec_tol(pp, nfft or nperseg or 256)).why(SPEC_WHY + "; complex values as (re, im) pairs")
    return fix


def gen_istft():
    fix = fx("istft", f"{SCIPY} scipy.signal.istft(Zxx, fs, window, nperseg, noverlap, nfft, input_onesided=True,"
             " boundary, time_axis=-1, freq_axis=-2, scaling)", "mojolearn.signal.istft(...)")
    r = rng("istft")
    rows = [("roundtrip_hann", (2, 256), 1.0, "hann", 64, None, None, True, "spectrum"),
            ("psd_hamming_nfft", (1, 200), 10.0, "hamming", 40, 30, 64, True, "psd"),
            ("no_boundary", (1, 160), 1.0, "hann", 32, None, None, False, "spectrum"),
            ("random_spectrum", None, 1.0, "hann", 16, None, None, True, "spectrum"),
            ("nfft_default_from_bins", (1, 200), 1.0, "hann", 40, None, 64, True, "spectrum")]
    for name, shape, fs, window, nperseg, noverlap, nfft, boundary, scaling in rows:
        if shape is None:
            z = r.normal(size=(1, 9, 12)) + 1j * r.normal(size=(1, 9, 12))
            z[..., 0, :] = z[..., 0, :].real
            z[..., -1, :] = z[..., -1, :].real
        else:
            x = r.normal(size=shape)
            _, _, z = ss.stft(x, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap, nfft=nfft,
                              boundary="zeros" if boundary else None, padded=True, scaling=scaling)
        zz = f32(interleave(z))
        z32 = zz[..., 0] + 1j * zz[..., 1]
        c = fix.case(name).op("SIG_ISTFT").word("OUTER", z32.shape[0]).word("NFREQ", z32.shape[-2])
        c.word("NSEG", z32.shape[-1]).input(zz, 0)
        # nfft_default_from_bins: the STFT was made with nfft 64 > nperseg 40; istft is called without nfft and must
        # take scipy's default, 2 (nfreq - 1) = 64, not nperseg (the bug fixed in signal/sig_decide.mojo)
        inv_nfft = None if name == "nfft_default_from_bins" else nfft
        seg_words(c, window, nperseg, noverlap, inv_nfft, False, True, scaling == "psd", fs)
        c.word("BOUNDARY", int(boundary))
        t, xr = ss.istft(z32, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap, nfft=inv_nfft,
                         input_onesided=True, boundary=boundary, scaling=scaling)
        c.output(xr, 1, 1e-4, spec_tol(xr, nfft or nperseg)).why(SPEC_WHY + " (the inverse: an irfft per segment,"
                                                                   " overlap-add, divided by the summed squared window)")
    return fix


# ---------------------------------------------------------------------------------------------------- wavelets

WAVE_WHY = ("float32 convolution with the float64 filters rounded to float32, against PyWavelets' float64 transform of"
            " the same float32 signal: rtol 1e-6, atol 16 eps32 max|x| sum|filter| per level")


def wave_tol(x, wavelet, levels=1):
    w = pywt.Wavelet(wavelet)
    g = float(np.sum(np.abs(w.dec_lo))) ** levels
    return 16.0 * EPS32 * float(np.max(np.abs(x))) * g * levels


def wave_code(name):
    """core/signal_lengths.mojo `wavelet_order`."""
    if name == "haar":
        return 1
    pairs = [f"1.{d}" for d in (1, 3, 5)] + [f"2.{d}" for d in (2, 4, 6, 8)] + [f"3.{d}" for d in (1, 3, 5, 7, 9)]
    pairs += ["4.4", "5.5", "6.8"]
    if name[:4] in ("bior", "rbio"):
        return (300 if name[0] == "b" else 400) + pairs.index(name[4:])
    if name.startswith("coif"):
        return 200 + int(name[4:])
    number = int(name[len(name.rstrip("0123456789")):])
    return number if name.startswith("db") or number < 4 else 100 + number


def refused_wavelets():
    """The discrete wavelets the product refuses: dmey, and those tools/oracle/gen_wavelet_choices.py could not derive (the
    REFUSED line of the file it writes, so it runs before this program)."""
    made = pathlib.Path(__file__).resolve().parents[2] / "src" / "signal" / "wavelet_choices.mojo"
    named = [line.split(":", 1)[1].split() for line in made.read_text().splitlines() if line.startswith("# REFUSED:")]
    return ["dmey"] + [name for name in (named[0] if named else []) if name != "none"]


def gen_wavelet_filters():
    refused = refused_wavelets()
    fix = fx("wavelet_filters", f"{PYWT} pywt.Wavelet(name).filter_bank, every discrete wavelet but {', '.join(refused)}",
             "signal/wavelets.mojo WaveletFilters(code): dec_lo, dec_hi, rec_lo, rec_hi")
    for name in pywt.wavelist(kind="discrete"):
        if name in refused:
            continue
        c = fix.case(name).op("SIG_WAVELET_FILTERS").word("WAVELET", wave_code(name))
        for f in pywt.Wavelet(name).filter_bank:
            c.output(f, 1, 0.0, 1e-9)
        c.why("float64 filters derived from their definitions against PyWavelets' tables: the longest Daubechies filter's"
              " roots are good to about 1e-12, and the transforms read the filters rounded to float32")
    return fix


def gen_dwt():
    fix = fx("dwt", f"{PYWT} pywt.dwt(data, wavelet, mode, axis)", "mojolearn.signal.dwt(data, wavelet, mode, axis)")
    r = rng("dwt")
    rows = []
    for wavelet in ("haar", "db2", "db4", "db8", "sym3"):
        for mode in ("symmetric", "zero", "constant", "reflect", "periodic", "antisymmetric"):
            rows.append((f"{wavelet}_{mode}", wavelet, mode, (2, 37), -1))
    rows += [("db3_axis0", "db3", "symmetric", (25, 3), 0), ("db6_short", "db6", "symmetric", (1, 5), -1),
             ("haar_one_sample", "haar", "symmetric", (1, 1), -1), ("db2_reflect_two", "db2", "reflect", (1, 2), -1)]
    for name, wavelet, mode, shape, axis in rows:
        x = f32(r.normal(size=shape))
        c = fix.case(name).op("SIG_DWT").word("WAVELET", WAVE[wavelet]).word("MODE", MODE[mode])
        signal_words(c, x, axis)
        ca, cd = pywt.dwt(x, wavelet, mode=mode, axis=axis)
        tol = wave_tol(x, wavelet)
        c.output(ca, 1, 1e-6, tol).output(cd, 1, 1e-6, tol).why(WAVE_WHY)
    return fix


def gen_idwt():
    fix = fx("idwt", f"{PYWT} pywt.idwt(cA, cD, wavelet, mode, axis)", "mojolearn.signal.idwt(cA, cD, wavelet, mode,"
             " axis)")
    r = rng("idwt")
    rows = [("haar", "haar", (2, 20), True, True), ("db2", "db2", (2, 21), True, True),
            ("db4_only_a", "db4", (1, 30), True, False), ("db3_only_d", "db3", (1, 30), False, True),
            ("db8", "db8", (3, 40), True, True), ("one_coefficient", "haar", (1, 1), True, True)]
    for name, wavelet, shape, has_a, has_d in rows:
        ca = f32(r.normal(size=shape)) if has_a else None
        cd = f32(r.normal(size=shape)) if has_d else None
        c = fix.case(name).op("SIG_IDWT").word("WAVELET", WAVE[wavelet]).word("MODE", MODE["symmetric"])
        c.word("HAS_A", int(has_a)).word("HAS_D", int(has_d))
        given = ca if ca is not None else cd
        c.word("OUTER", shape[0]).word("N", shape[1]).word("INNER", 1)
        if ca is not None:
            c.input(ca, 0)
        if cd is not None:
            c.input(cd, 0)
        y = pywt.idwt(ca, cd, wavelet, mode="symmetric", axis=-1)
        c.output(y, 1, 1e-6, wave_tol(given, wavelet) * 2).why(WAVE_WHY)
    return fix


def gen_wavedec():
    fix = fx("wavedec", f"{PYWT} pywt.wavedec(data, wavelet, mode, level, axis)",
             "mojolearn.signal.wavedec(data, wavelet, mode, level, axis)")
    r = rng("wavedec")
    rows = [("db2_default_level", "db2", "symmetric", None, (2, 128), -1),
            ("haar_level3", "haar", "zero", 3, (1, 100), -1),
            ("db4_periodic", "db4", "periodic", 2, (1, 90), -1),
            ("db3_axis0", "db3", "reflect", None, (64, 2), 0),
            ("level0", "db2", "symmetric", 0, (1, 16), -1),
            ("level_above_max", "db2", "symmetric", 5, (1, 20), -1)]
    for name, wavelet, mode, level, shape, axis in rows:
        x = f32(r.normal(size=shape))
        c = fix.case(name).op("SIG_WAVEDEC").word("WAVELET", WAVE[wavelet]).word("MODE", MODE[mode])
        c.word("LEVEL", -1 if level is None else level)
        signal_words(c, x, axis)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coeffs = pywt.wavedec(x, wavelet, mode=mode, level=level, axis=axis)
        lv = len(coeffs) - 1
        for k, a in enumerate(coeffs):
            c.output(a, 1, 1e-6, wave_tol(x, wavelet, max(lv, 1)))
        c.why(WAVE_WHY + " (levels: the bound to the power of the level count)")
    return fix


def gen_waverec():
    fix = fx("waverec", f"{PYWT} pywt.waverec(coeffs, wavelet, mode, axis)",
             "mojolearn.signal.waverec(coeffs, wavelet, mode, axis)")
    r = rng("waverec")
    rows = [("db2_roundtrip_odd", "db2", "symmetric", (2, 101)), ("haar_even", "haar", "zero", (1, 64)),
            ("db4_periodic", "db4", "periodic", (1, 77)), ("db3_random_coeffs", "db3", "symmetric", None)]
    for name, wavelet, mode, shape in rows:
        if shape is None:
            coeffs = [r.normal(size=(1, n)) for n in (9, 9, 14, 24)]
        else:
            coeffs = pywt.wavedec(r.normal(size=shape), wavelet, mode=mode, level=2)
        coeffs = [f32(a) for a in coeffs]
        c = fix.case(name).op("SIG_WAVEREC").word("WAVELET", WAVE[wavelet]).word("MODE", MODE[mode])
        c.word("COEFS", len(coeffs)).word("OUTER", coeffs[0].shape[0]).word("INNER", 1)
        for a in coeffs:
            c.input(a, 0)
        y = pywt.waverec(coeffs, wavelet, mode=mode)
        xmax = max(float(np.max(np.abs(a))) for a in coeffs)
        c.output(y, 1, 1e-6, 16.0 * EPS32 * xmax * float(np.sum(np.abs(pywt.Wavelet(wavelet).rec_lo))) ** 3 * 3)
        c.why(WAVE_WHY + " (three levels of reconstruction)")
    return fix


def gen_waveletpacket():
    fix = fx("WaveletPacket", f"{PYWT} pywt.WaveletPacket(data, wavelet, mode, maxlevel, axis): every node at"
             " maxlevel (natural order), then reconstruct()", "mojolearn.signal.WaveletPacket(data, wavelet, mode,"
             " maxlevel)")
    r = rng("wp")
    rows = [("db2_level3", "db2", "symmetric", 3, (1, 64)), ("haar_default", "haar", "zero", None, (2, 32)),
            ("db3_level2_odd", "db3", "periodic", 2, (1, 45))]
    for name, wavelet, mode, maxlevel, shape in rows:
        x = f32(r.normal(size=shape))
        wp = pywt.WaveletPacket(x, wavelet, mode=mode, maxlevel=maxlevel, axis=-1)
        lv = wp.maxlevel
        c = fix.case(name).op("SIG_WAVELET_PACKET").word("WAVELET", WAVE[wavelet]).word("MODE", MODE[mode])
        c.word("MAXLEVEL", -1 if maxlevel is None else maxlevel)
        signal_words(c, x, -1)
        tol = wave_tol(x, wavelet, lv)
        for node in wp.get_level(lv, order="natural"):
            c.output(node.data, 1, 1e-6, tol)
        c.output(wp.reconstruct(update=False), 1, 1e-6, 2 * tol)
        c.why(WAVE_WHY + "; the nodes at maxlevel in natural order, then the reconstruction")
    return fix


def gen_cwt():
    fix = fx("cwt", f"{PYWT} pywt.cwt(data, scales, wavelet, sampling_period, method='conv', axis)",
             "mojolearn.signal.cwt(data, scales, wavelet, sampling_period)")
    r = rng("cwt")
    rows = [("morl", "morl", [1.0, 2.0, 4.5, 8.0], 1.0, (1, 128), -1),
            ("mexh_period", "mexh", [0.8, 3.0, 10.0], 0.01, (2, 100), -1),
            ("morl_axis0", "morl", [2.0, 5.0], 1.0, (64, 2), 0),
            ("mexh_short_signal", "mexh", [6.0], 1.0, (1, 10), -1)]
    for name, wavelet, scales, period, shape, axis in rows:
        x = f32(r.normal(size=shape))
        c = fix.case(name).op("SIG_CWT").word("KIND", 1 if wavelet == "morl" else 2).float("PERIOD", period)
        signal_words(c, x, axis)
        c.input64(scales, 0)
        coefs, freqs = pywt.cwt(x, scales, wavelet, sampling_period=period, method="conv", axis=axis)
        # audit-o3 (2026-12-05): the 1024-word table of precision 10 stands in for the taps' sum on purpose: the taps
        # of scale s are ceil(16 s + 1) words of the integrated wavelet, so for every scale here (at most 10, 161
        # taps) the whole table's sum|int_psi| is an upper bound of the convolution's; pywt.cwt itself runs at its
        # default precision 12, as the product
        int_psi, _ = pywt.integrate_wavelet(wavelet, precision=10)
        smax = max(scales)
        tol = 16.0 * EPS32 * math.sqrt(smax) * float(np.sum(np.abs(int_psi))) * float(np.max(np.abs(x)))
        c.output(coefs, 1, 1e-5, tol).output(freqs, 1, 1e-12, 0.0)
        c.why("float32 convolution with the integrated wavelet rounded to float32 against PyWavelets' float64: atol"
              " 16 eps32 sqrt(max scale) sum|int_psi| max|x|, rtol 1e-5; the frequencies float64 (rtol 1e-12)")
    return fix


# ---------------------------------------------------------------------------------------------------- change points


def ref_cusum(x, target, k):
    sp = np.zeros_like(x)
    sn = np.zeros_like(x)
    up = np.zeros(x.shape[:-1])
    dn = np.zeros(x.shape[:-1])
    for t in range(x.shape[-1]):
        up = np.maximum(0.0, up + (x[..., t] - target) - k)
        dn = np.maximum(0.0, dn + (target - x[..., t]) - k)
        sp[..., t] = up
        sn[..., t] = dn
    return sp, sn


def gen_cusum():
    fix = fx("cusum", "float64 numpy transcription of Page's two-sided tabular CUSUM (the public docstring's formula;"
             " no library in the environment): S+_t = max(0, S+_{t-1} + (x_t - target) - k), S-_t the mirror",
             "mojolearn.signal.cusum(x, target, k, axis)")
    r = rng("cusum")
    for name, shape, target, k in (("step", (2, 100), 0.0, 0.5), ("target_k", (3, 80), 0.4, 0.1),
                                   ("no_slack", (1, 60), 0.0, 0.0), ("one_sample", (1, 1), 1.0, 0.25)):
        x = r.normal(size=shape)
        x[..., shape[-1] // 2:] += 1.0
        x = f32(x)
        target32, k32 = float(np.float32(target)), float(np.float32(k))
        sp, sn = ref_cusum(x, target32, k32)
        c = fix.case(name).op("SIG_CUSUM").float("TARGET", target).float("K", k)
        signal_words(c, x, -1)
        tol = 8.0 * EPS32 * shape[-1] * (float(np.max(np.abs(x))) + abs(target) + k)
        c.output(sp, 1, 1e-6, tol).output(sn, 1, 1e-6, tol)
        c.why("a float32 recursion against float64: atol 8 eps32 n (max|x| + |target| + k), the rounding of each step"
              " carried through the sum")
    return fix


RUPTURES = importlib.metadata.version("ruptures")


def ref_pelt(signal, min_size, jump, pen):
    """ruptures 1.1 Pelt._seg with CostL2 (error = var(axis=0).sum() * len), transcribed; returns the breakpoints
    (predict's sorted list, the last n)."""
    n = signal.shape[0]

    def error(s, e):
        sub = signal[s:e]
        return float(sub.var(axis=0).sum() * (e - s))

    partitions = {0: {(0, 0): 0}}
    admissible = []
    ind = [k for k in range(0, n, jump) if k >= min_size]
    ind += [n]
    for bkp in ind:
        new_adm_pt = math.floor((bkp - min_size) / jump) * jump
        admissible.append(new_adm_pt)
        subproblems = []
        for t in admissible:
            try:
                tmp = partitions[t].copy()
            except KeyError:
                continue
            tmp.update({(t, bkp): error(t, bkp) + pen})
            subproblems.append(tmp)
        partitions[bkp] = min(subproblems, key=lambda d: sum(d.values()))
        admissible = [t for t, part in zip(admissible, subproblems)
                      if sum(part.values()) <= sum(partitions[bkp].values()) + pen]
    best = partitions[n]
    del best[(0, 0)]
    return sorted(e for s, e in best.keys())


def gen_pelt():
    fix = fx("Pelt", f"ruptures {RUPTURES} Pelt(model='l2', min_size, jump).fit(signal).predict(pen)",
             "mojolearn.signal.Pelt(model='l2', min_size, jump).fit(signal).predict(pen)")
    r = rng("pelt")
    rows = [("two_steps", 150, 1, 2, 5, 3.0, [50, 100], 1.0), ("defaults_d3", 200, 3, 2, 5, 10.0, [60, 130], 1.0),
            ("jump1_min5", 90, 1, 5, 1, 5.0, [30, 61], 0.5), ("no_change", 80, 2, 2, 5, 20.0, [], 1.0),
            ("min_size_equals_jump", 120, 1, 10, 10, 4.0, [40, 80], 1.0), ("pen_zero", 30, 1, 2, 5, 0.0, [15], 1.0)]
    for name, n, d, min_size, jump, pen, steps, noise in rows:
        x = r.normal(scale=noise, size=(n, d))
        level = 0.0
        for k, s in enumerate(steps):
            level += 4.0 * (1 if k % 2 == 0 else -1.5)
            x[s:] += level
        bkps = [int(b) for b in rpt.Pelt(model="l2", min_size=min_size, jump=jump).fit(x).predict(pen=pen)]
        # the transcription above must agree with the library it was written from (it is kept as the documented
        # algorithm the check names; ruptures decides the expectation)
        assert bkps == ref_pelt(x, min_size, jump, pen), name
        c = fix.case(name).op("SIG_PELT").word("N", n).word("D", d).word("MIN_SIZE", min_size).word("JUMP", jump)
        c.float("PEN", pen).input64(x, 0)
        c.output([len(bkps)] + bkps, 1, 0.0, 0.0)
        c.why("the breakpoints are integers chosen by float64 comparisons: exact (count first, then the breakpoints)")
    return fix


def ref_bocpd(data, lam, alpha, beta, kappa, mu):
    """bayesian_changepoint_detection.online_changepoint_detection with constant_hazard(lam) and
    StudentT(alpha, beta, kappa, mu), transcribed."""
    n = len(data)
    maxes = np.zeros(n + 1, dtype=np.int64)
    R = np.zeros((n + 1, n + 1))
    R[0, 0] = 1.0
    mu0, kappa0, alpha0, beta0 = np.array([mu]), np.array([kappa]), np.array([alpha]), np.array([beta])
    m, k, a, b = mu0.copy(), kappa0.copy(), alpha0.copy(), beta0.copy()
    for t, x in enumerate(data):
        pred = st.t.pdf(x=x, df=2 * a, loc=m, scale=np.sqrt(b * (k + 1) / (a * k)))
        H = np.full(t + 1, 1.0 / lam)
        R[1:t + 2, t + 1] = R[0:t + 1, t] * pred * (1 - H)
        R[0, t + 1] = np.sum(R[0:t + 1, t] * pred * H)
        R[:, t + 1] = R[:, t + 1] / np.sum(R[:, t + 1])
        m, k, a, b = (np.concatenate((mu0, (k * m + x) / (k + 1))), np.concatenate((kappa0, k + 1.0)),
                      np.concatenate((alpha0, a + 0.5)), np.concatenate((beta0, b + (k * (x - m) ** 2) / (2.0 * (k + 1.0)))))
        maxes[t] = R[:, t].argmax()
    return R, maxes


def gen_bocpd():
    fix = fx("online_changepoint_detection", "bayesian_changepoint_detection online_changepoint_detection(data,"
             " partial(constant_hazard, lam), StudentT(alpha, beta, kappa, mu)) transcribed in float64 numpy with"
             f" {SCIPY} scipy.stats.t.pdf (the package is not in the environment)",
             "mojolearn.signal.online_changepoint_detection(data, lam, alpha, beta, kappa, mu)")
    r = rng("bocpd")
    rows = [("defaults_step", 60, 250.0, 0.1, 0.01, 1.0, 0.0), ("short_lam", 40, 20.0, 1.0, 1.0, 1.0, 0.0),
            ("prior_mean", 30, 100.0, 2.0, 0.5, 0.5, 3.0), ("one_sample", 1, 250.0, 0.1, 0.01, 1.0, 0.0)]
    for name, n, lam, alpha, beta, kappa, mu in rows:
        x = r.normal(size=n)
        x[n // 2:] += 3.0
        R, maxes = ref_bocpd(x, lam, alpha, beta, kappa, mu)
        c = fix.case(name).op("SIG_BOCPD").word("N", n).float("LAM", lam).float("ALPHA", alpha).float("BETA", beta)
        c.float("KAPPA", kappa).float("MU", mu).input64(x, 0)
        c.output(R, 1, 1e-8, 1e-13).output(maxes.astype(float), 1, 0.0, 0.0)
        c.why("float64 on both sides (Mojolearn's Stirling log Gamma against SciPy's t.pdf): R within rtol 1e-8 +"
              " 1e-13, the MAP run lengths exact")
    return fix


BUILDERS = [gen_lfilter, gen_sosfilt, gen_filtfilt, gen_sosfiltfilt, gen_upfirdn, gen_resample_poly, gen_get_window,
            gen_firwin, gen_butter, gen_cheby1, gen_cheby2, gen_lfilter_zi, gen_sosfilt_zi, gen_welch, gen_periodogram,
            gen_stft, gen_spectrogram, gen_csd, gen_istft, gen_wavelet_filters, gen_dwt, gen_idwt, gen_wavedec, gen_waverec,
            gen_waveletpacket, gen_cwt, gen_cusum, gen_pelt, gen_bocpd]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
