#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The oracle fixtures of the spectral estimators (lane new-signal, 2026-12-06; audit-new-signal): checks/oracle_fixtures/
signal_spectral/, one file per public function, written ONCE, offline, from the reference libraries; the Mojo check
checks/native_tests/oracle_signal_spectral.mojo compares the entry's outputs to them. A TESTING TOOL: never product
code, never run by a test or the product.

References (each file's `reference` line carries the version): scipy.signal.windows.dpss and scipy.signal.lombscargle
(SciPy >= 1.15: weights, floating_mean, normalize='amplitude'); mne.time_frequency.psd_array_multitaper (MNE);
astropy.timeseries.LombScargle (.model, .false_alarm_probability). The multitaper F-test has no library in this venv
(nitime is not installed): its fixture is Thomson's statistic (Percival and Walden 1993, eq. 499c) written out in
numpy float64 over SciPy's tapers with MNE's low_bias rule, an independent computation, never our output. Every
refusal text is the library's own message, captured by calling it (`refusal`), never typed.

The words (the check maps them onto the entry's request, signal/spectral_entry.mojo):
  dpss            M, KMAX (NONE for None), SYM, NORM (NONE None, APPROXIMATE, SUBSAMPLE: the entry's words, else
                  the int given), RATIOS; float NW; outputs slot 0 the windows, slot 1 the ratios
  multitaper      S, T (input 0: the signals, float32 words, S x T), ADAPTIVE, LOW_BIAS, NORMALIZATION (0 length,
                  1 full), OUTPUT (0 power, 1 complex: (re, im) pairs), REMOVE_DC, MAX_ITER; floats SFREQ, FMIN, FMAX,
                  BW (NaN: None); outputs slot 0 the estimate, slot 1 the freqs
  ftest           S, T (input 0), LOW_BIAS, REMOVE_DC; floats SFREQ, FMIN, FMAX, BW; outputs slot 0 the F
                  statistics (S x F), slot 1 the amplitudes ((re, im) pairs, S x F x 2), slot 2 the freqs
  lombscargle     N, F, PRECENTER, NORMALIZE (0 power, 1 normalize, 2 amplitude: (re, im) pairs), FLOATING, UNIT
                  (0 angular, 1 cycles), HAS_W; in64 0 x, 1 y, 2 freqs, 3 weights; output slot 0
  model           N, M, PRECENTER, FLOATING, UNIT, HAS_W; float FREQ; in64 0 x, 1 y, 2 x_fit, 3 weights
  fap             N, P, UNIT, METHOD (0 baluev, 1 davies, 2 naive, 3 single), HAS_DY; float FMAX; in64 0 x,
                  1 power, 2 dy

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal_spectral.py --write
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import scipy.signal as ss
import mne
from mne.time_frequency import psd_array_multitaper
import astropy
from astropy.timeseries import LombScargle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "signal_spectral"
SEED = 20261206
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal_spectral.py --write"
SCIPY = f"scipy {scipy.__version__}"
MNE = f"mne {mne.__version__}"
ASTROPY = f"astropy {astropy.__version__}"
#: signal/spectral_entry.mojo DPSS_WORD_NONE, DPSS_NORM_WORD_APPROXIMATE, DPSS_NORM_WORD_SUBSAMPLE
NONE = -(2 ** 63)
NORM = {None: NONE, "approximate": -(2 ** 62), "subsample": -6917529027641081856, 2: 2}
LSNORM = {"power": 0, "normalize": 1, "amplitude": 2}
FAP = {"baluev": 0, "davies": 1, "naive": 2, "single": 3}


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn.signal." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def refusal(fn, *args, **kwargs):
    """The library's own refusal of a call: 'ValueError: <message>' (raises if the call is accepted)."""
    try:
        fn(*args, **kwargs)
    except ValueError as err:
        return "ValueError: " + str(err)
    raise AssertionError(f"{fn.__name__}{args} {kwargs} was accepted; the fixture expects a refusal")


def gen_dpss():
    # lane w671 (T6): dpss is mojolearn.signal.windows.dpss, SciPy's module (the file stays dpss.oracle)
    fix = Fixture(FAMILY, "mojolearn.signal.windows.dpss",
                  f"{SCIPY} scipy.signal.windows.dpss(M, NW, Kmax, sym, norm, return_ratios)",
                  "mojolearn.signal.windows.dpss(M, NW, Kmax=..., sym=..., norm=..., return_ratios=...)", REGEN)
    rows = [("single_default", 64, 2.5, None, True, None),
            ("periodic_eight", 128, 4.0, 8, False, None),
            ("odd_length", 101, 3.0, 5, True, None),
            ("approximate_kmax", 64, 2.0, 3, True, "approximate"),
            ("subsample_even", 64, 2.0, 2, True, "subsample"),
            ("subsample_odd_ignored", 63, 2.0, 2, True, "subsample"),
            ("subsample_periodic_odd", 63, 2.0, 2, False, "subsample"),
            ("l2_single", 50, 1.5, None, False, 2),
            ("long", 1000, 4.0, 7, False, None)]
    for name, m, nw, kmax, sym, norm in rows:
        w, r = ss.windows.dpss(m, nw, Kmax=kmax, sym=sym, norm=norm, return_ratios=True)
        c = fix.case(name).op("DPSS")
        c.word("M", m).word("KMAX", NONE if kmax is None else kmax).word("SYM", int(sym)).word("NORM", NORM[norm])
        c.word("RATIOS", 1).float("NW", nw)
        c.output(np.atleast_2d(w), 1, 1e-9, 1e-11).output(np.atleast_1d(r), 1, 1e-9, 1e-12)
        c.why("float64 on both sides; LAPACK's stebz/stein and the ratios' FFT round differently from the bisection, "
              "inverse iteration and direct lag sums (signal/dpss.mojo), well inside 1e-9")
    # SciPy's refusals, in its order (norm after the length guard, then Kmax, then NW); the texts are SciPy's own
    for name, m, nw, kmax, norm in (("nw_too_large", 16, 8.0, 2, None), ("kmax_too_large", 16, 2.0, 17, None),
                                    ("kmax_negative", 16, 2.0, -1, None), ("norm_int_zero", 16, 2.0, 2, 0),
                                    ("norm_int_one", 16, 2.0, 2, 1)):
        text = refusal(ss.windows.dpss, m, nw, Kmax=kmax, norm=norm)
        c = fix.case(name).op("DPSS").word("M", m).word("KMAX", kmax).word("SYM", 1)
        # an int norm reaches the entry as itself (int_code); None and the spellings as the entry's words
        c.word("NORM", NORM.get(norm, norm)).word("RATIOS", 0).float("NW", nw)
        c.refuse(text)
    return fix


def mt_case(fix, name, x, sfreq, fmin, fmax, bw, adaptive, low_bias, normalization, output):
    c = fix.case(name).op("MULTITAPER")
    s, t = x.shape
    c.word("S", s).word("T", t).word("ADAPTIVE", int(adaptive)).word("LOW_BIAS", int(low_bias))
    c.word("NORMALIZATION", 0 if normalization == "length" else 1).word("OUTPUT", 0 if output == "power" else 1)
    c.word("REMOVE_DC", 1).word("MAX_ITER", 150)
    c.float("SFREQ", sfreq).float("FMIN", fmin).float("FMAX", fmax).float("BW", bw if bw is not None else np.nan)
    c.input(x, 0)
    res = psd_array_multitaper(x.astype(np.float64), sfreq, fmin=fmin, fmax=fmax, bandwidth=bw, adaptive=adaptive,
                               low_bias=low_bias, normalization=normalization, output=output, verbose=False)
    if output == "power":
        psd, freqs = res
        c.output(psd, 1, 2e-4, 2e-4 * float(np.max(np.abs(psd))))
    else:
        psd, freqs, weights = res
        pairs = np.stack([psd.real, psd.imag], axis=-1)
        c.output(pairs, 1, 2e-4, 2e-4 * float(np.max(np.abs(pairs))))
    c.output(freqs, 1, 1e-15, 0.0)
    c.why("float32 tapered spectra and sums (the signal family's words) against MNE's float64; frequencies exact")
    return c


def gen_multitaper():
    fix = fx("psd_array_multitaper", f"{MNE} mne.time_frequency.psd_array_multitaper(x, sfreq, fmin, fmax, bandwidth,"
             " adaptive, low_bias, normalization, remove_dc=True, output)", "mojolearn.signal.psd_array_multitaper(...)")
    r = rng("multitaper")
    t = np.arange(500) / 250.0
    eeg = np.stack([np.sin(2 * np.pi * 10.0 * t) + 0.5 * r.normal(size=t.size) for _ in range(6)])
    mt_case(fix, "defaults", f32(eeg).astype(np.float32), 250.0, 0.0, np.inf, None, False, True, "length", "power")
    mt_case(fix, "band_bw", f32(eeg).astype(np.float32), 250.0, 1.0, 40.0, 2.0, False, True, "full", "power")
    mt_case(fix, "adaptive", f32(eeg[:3]).astype(np.float32), 250.0, 0.0, 100.0, 4.0, True, True, "length", "power")
    mt_case(fix, "adaptive_one_signal_full", f32(eeg[:1]).astype(np.float32), 250.0, 2.0, 60.0, 6.0, True, True,
            "full", "power")
    mt_case(fix, "complex", f32(eeg[:2, :256]).astype(np.float32), 250.0, 5.0, 30.0, 3.0, False, True, "length",
            "complex")
    mt_case(fix, "odd_no_low_bias", f32(r.normal(size=(2, 301))).astype(np.float32), 100.0, 0.0, np.inf, 6.0, False,
            False, "length", "power")
    text = refusal(psd_array_multitaper, np.zeros((1, 100)), 100.0, bandwidth=0.5, verbose=False)
    c = fix.case("half_bandwidth_too_small").op("MULTITAPER").word("S", 1).word("T", 100).word("ADAPTIVE", 0)
    c.word("LOW_BIAS", 1).word("NORMALIZATION", 0).word("OUTPUT", 0).word("REMOVE_DC", 1).word("MAX_ITER", 150)
    c.float("SFREQ", 100.0).float("FMIN", 0.0).float("FMAX", np.inf).float("BW", 0.5)
    c.input(np.zeros((1, 100), dtype=np.float32), 0)
    c.refuse(text)
    return fix


def thomson_ftest(x, sfreq, bw, low_bias=True):
    """Thomson's harmonic F-test in numpy float64 (Percival and Walden 1993, eq. 499c): SciPy's periodic tapers of
    half-bandwidth bw T / (2 sfreq), int(2 NW) of them, MNE's low_bias (ratio > 0.9, else the most concentrated), the
    demeaned signals' tapered rfft X_k, U_k = sum_t w_k(t); mu = sum_k U_k X_k / sum_k U_k^2 and
    F = (K - 1) |mu|^2 sum_k U_k^2 / sum_k |X_k - mu U_k|^2. Returns F (S x F), mu (S x F), the frequencies."""
    s, t = x.shape
    half = bw * t / (2.0 * sfreq)
    tap, ratios = ss.windows.dpss(t, half, int(2 * half), sym=False, norm=2, return_ratios=True)
    keep = ratios > 0.9 if low_bias else np.ones(ratios.size, dtype=bool)
    if not keep.any():
        keep = np.zeros(ratios.size, dtype=bool)
        keep[np.argmax(ratios)] = True
    tap = tap[keep]
    xd = x.astype(np.float64)
    xd = xd - xd.mean(axis=-1, keepdims=True)
    spec = np.fft.rfft(xd[:, None, :] * tap[None, :, :], axis=-1)
    u = tap.sum(axis=-1)
    u2 = float((u * u).sum())
    mu = (u[None, :, None] * spec).sum(axis=1) / u2
    resid = (np.abs(spec - mu[:, None, :] * u[None, :, None]) ** 2).sum(axis=1)
    stat = (u.size - 1) * np.abs(mu) ** 2 * u2 / resid
    return stat, mu, np.fft.rfftfreq(t, 1.0 / sfreq)


def gen_ftest():
    fix = fx("multitaper_ftest", f"{SCIPY} scipy.signal.windows.dpss + numpy {np.__version__} rfft: Thomson's harmonic"
             " F-test (Percival and Walden 1993 eq. 499c) on MNE's tapers (low_bias ratio > 0.9), written out in numpy"
             " float64", "mojolearn.signal.multitaper_ftest(x, sfreq, fmin, fmax, bandwidth, low_bias, remove_dc)")
    r = rng("ftest")
    for name, s, t, sfreq, bw, fmin, fmax in (("line_in_noise", 2, 512, 256.0, 4.0, 0.0, np.inf),
                                              ("odd_band", 3, 301, 100.0, 3.0, 5.0, 30.0)):
        tt = np.arange(t) / sfreq
        x = np.stack([np.cos(2 * np.pi * 20.0 * tt + 0.3 * i) + 0.5 * r.normal(size=t) for i in range(s)])
        x = f32(x).astype(np.float32)
        stat, mu, freqs = thomson_ftest(x, sfreq, bw)
        mask = (freqs >= fmin) & (freqs <= fmax)
        amp = np.stack([mu.real, mu.imag], axis=-1)[:, mask]
        c = fix.case(name).op("FTEST").word("S", s).word("T", t).word("LOW_BIAS", 1).word("REMOVE_DC", 1)
        c.float("SFREQ", sfreq).float("FMIN", fmin).float("FMAX", fmax).float("BW", bw)
        c.input(x, 0)
        c.output(stat[:, mask], 1, 1e-3, 1e-4 * float(np.max(stat[:, mask])))
        c.output(amp, 1, 1e-3, 1e-4 * float(np.max(np.abs(amp))))
        c.output(freqs[mask], 1, 1e-15, 0.0)
        c.why("float32 tapered spectra (the signal family's words) against numpy float64; F is a ratio of sums of "
              "squares, so a bin far below the line carries the spectra's error relative to the largest bin")
    return fix


def ls_case(fix, name, x, y, freqs, weights, precenter, normalize, floating, unit):
    c = fix.case(name).op("LOMBSCARGLE")
    c.word("N", x.size).word("F", freqs.size).word("PRECENTER", int(precenter)).word("NORMALIZE", LSNORM[normalize])
    c.word("FLOATING", int(floating)).word("UNIT", unit).word("HAS_W", int(weights is not None))
    c.input64(x, 0).input64(y, 0).input64(freqs, 0).input64(weights if weights is not None else [1.0], 0)
    w_ang = freqs * (2 * np.pi) if unit == 1 else freqs
    p = ss.lombscargle(x, y, w_ang, precenter=precenter, normalize=normalize, weights=weights,
                       floating_mean=floating)
    if normalize == "amplitude":
        p = np.stack([p.real, p.imag], axis=-1)
    c.output(p, 1, 1e-9, 1e-12 * float(np.max(np.abs(p)) + 1.0))
    c.why("float64 on both sides; tau enters as a rotation (half-angle cos / sin) where SciPy evaluates cos(wt - tau);"
          " cos / sin by the exactly reduced sin(pi u)")
    return c


def gen_lombscargle():
    fix = fx("lombscargle", f"{SCIPY} scipy.signal.lombscargle(x, y, freqs, precenter, normalize, weights,"
             " floating_mean)", "mojolearn.signal.lombscargle(...)")
    r = rng("lombscargle")
    x = np.sort(r.uniform(0.0, 50.0, 120))
    y = 2.0 * np.sin(2 * np.pi * 0.31 * x + 0.4) + 0.7 + 0.3 * r.normal(size=x.size)
    w = r.uniform(0.5, 2.0, x.size)
    f_ang = np.linspace(0.05, 4.0, 300)
    ls_case(fix, "power_angular", x, y, f_ang, None, False, "power", False, 0)
    ls_case(fix, "normalize_floating_weights", x, y, f_ang, w, False, "normalize", True, 0)
    ls_case(fix, "amplitude_precenter", x, y, f_ang[:50], None, True, "amplitude", False, 0)
    ls_case(fix, "amplitude_floating_weights", x, y, f_ang[::3], w, False, "amplitude", True, 0)
    ls_case(fix, "cycles_unit", x, y, np.linspace(0.01, 0.6, 200), w, False, "normalize", True, 1)
    xl = 59000.0 + np.sort(r.uniform(0.0, 300.0, 80))
    yl = np.cos(2 * np.pi * 0.11 * xl) + 0.1 * r.normal(size=xl.size)
    ls_case(fix, "large_times_cycles", xl, yl, np.linspace(0.02, 0.5, 400), None, False, "normalize", True, 1)
    # an evenly sampled series: CC - SS and CS vanish together at multiples of the Nyquist rate, 2 tau near +-pi
    xe = np.arange(64) * 0.5
    ye = np.cos(1.7 * xe) + 0.2 * r.normal(size=xe.size)
    ls_case(fix, "even_sampling_tau_edges", xe, ye, np.linspace(0.1, 2 * np.pi - 0.1, 250), None, False, "normalize",
            True, 0)
    return fix


def gen_model():
    fix = fx("lombscargle_model", f"{ASTROPY} astropy.timeseries.LombScargle(t, y, dy, fit_mean=True,"
             " center_data=True).model(t_fit, frequency)", "mojolearn.signal.lombscargle_model(...)")
    r = rng("model")
    x = np.sort(r.uniform(0.0, 20.0, 90))
    y = 1.5 * np.cos(2 * np.pi * 0.7 * x - 1.0) + 0.2 + 0.2 * r.normal(size=x.size)
    dy = r.uniform(0.1, 0.4, x.size)
    xf = np.linspace(0.0, 20.0, 64)
    for name, err in (("unweighted", None), ("dy_weights", dy)):
        ls = LombScargle(x, y, err, fit_mean=True, center_data=True)
        want = ls.model(xf, 0.7)
        c = fix.case(name).op("MODEL").word("N", x.size).word("M", xf.size).word("PRECENTER", 0)
        c.word("FLOATING", 1).word("UNIT", 1).word("HAS_W", int(err is not None)).float("FREQ", 0.7)
        c.input64(x, 0).input64(y, 0).input64(xf, 0).input64(1.0 / err ** 2 if err is not None else [1.0], 0)
        c.output(want, 1, 1e-9, 1e-10).why("float64 least squares on both sides (astropy solves the normal equations)")
    return fix


def gen_fap():
    fix = fx("lombscargle_false_alarm_probability", f"{ASTROPY} astropy.timeseries.LombScargle(t, y, dy,"
             " normalization='standard').false_alarm_probability(power, method, maximum_frequency)",
             "mojolearn.signal.lombscargle_false_alarm_probability(...)")
    r = rng("fap")
    x = np.sort(r.uniform(0.0, 100.0, 60))
    y = r.normal(size=x.size)
    dy = r.uniform(0.5, 1.5, x.size)
    # the high powers reach false-alarm probabilities near 1e-12, where the log1p / expm1 forms decide the digits
    power = np.array([0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.7, 0.8])
    for method in ("baluev", "davies", "naive", "single"):
        for name, err in (("", None), ("_dy", dy)):
            ls = LombScargle(x, y, err, normalization="standard")
            want = ls.false_alarm_probability(power, method=method, maximum_frequency=2.0)
            # native-fix2 (2026-12-08): astropy does not use maximum_frequency itself: autofrequency snaps it to its
            # grid, fmin + df (Nf - 1) with df = 1 / baseline / samples_per_peak (core.py:240-255), and that is the
            # fmax its _statistics read. Mojolearn's fmax IS the highest frequency searched (no grid), so the case
            # records astropy's snapped value (was 2.0: every fmax-dependent word 3.6e-4 relative off)
            fmax = float(ls.autofrequency(maximum_frequency=2.0, return_freq_limits=True)[1])
            c = fix.case(method + name).op("FAP").word("N", x.size).word("P", power.size).word("UNIT", 1)
            c.word("METHOD", FAP[method]).word("HAS_DY", int(err is not None)).float("FMAX", fmax)
            c.input64(x, 0).input64(power, 0).input64(err if err is not None else [1.0], 0)
            c.output(want, 1, 1e-8, 1e-300).why("float64; lgamma, exp, log and pow through the portable float64 seams, "
                                                "log1p / expm1 in astropy's forms (relative tolerance only)")
    return fix


BUILDERS = [gen_dpss, gen_multitaper, gen_ftest, gen_lombscargle, gen_model, gen_fap]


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
