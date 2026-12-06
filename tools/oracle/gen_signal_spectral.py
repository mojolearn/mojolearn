#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The oracle fixtures of the spectral estimators (lane new-signal, 2026-12-06): checks/oracle_fixtures/
signal_spectral/, one file per public function, written ONCE, offline, from the reference libraries; the Mojo check
checks/native_tests/oracle_signal_spectral.mojo compares the entry's outputs to them. A TESTING TOOL: never product
code, never run by a test or the product.

References (each file's `reference` line carries the version): scipy.signal.windows.dpss and scipy.signal.lombscargle
(SciPy >= 1.15: weights, floating_mean, normalize='amplitude'); mne.time_frequency.psd_array_multitaper (MNE);
astropy.timeseries.LombScargle (.model, .false_alarm_probability). The multitaper F-test has no library reference
here (nitime's is not installed): its check is the analytic one of signal/checks/spectral_suite.mojo.

The words (the check maps them onto the entry's request, signal/spectral_entry.mojo):
  dpss            M, KMAX (-1 None), SYM, NORM (-1 None, 0 approximate, 1 subsample, 2), RATIOS; float NW;
                  outputs slot 0 the windows, slot 1 the ratios
  multitaper      S, T (input 0: the signals, float32 words, S x T), ADAPTIVE, LOW_BIAS, NORMALIZATION (0 length,
                  1 full), OUTPUT (0 power, 1 complex: (re, im) pairs), REMOVE_DC, MAX_ITER, HAS_BW; floats SFREQ,
                  FMIN, FMAX, BW; outputs slot 0 the estimate, slot 1 the freqs, slot 2 the weights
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
NORM = {None: -1, "approximate": 0, "subsample": 1, 2: 2}
LSNORM = {"power": 0, "normalize": 1, "amplitude": 2}
FAP = {"baluev": 0, "davies": 1, "naive": 2, "single": 3}


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn.signal." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def gen_dpss():
    fix = fx("dpss", f"{SCIPY} scipy.signal.windows.dpss(M, NW, Kmax, sym, norm, return_ratios)",
             "mojolearn.signal.dpss(M, NW, Kmax=..., sym=..., norm=..., return_ratios=...)")
    rows = [("single_default", 64, 2.5, None, True, None),
            ("periodic_eight", 128, 4.0, 8, False, None),
            ("odd_length", 101, 3.0, 5, True, None),
            ("approximate_kmax", 64, 2.0, 3, True, "approximate"),
            ("subsample_even", 64, 2.0, 2, True, "subsample"),
            ("subsample_odd_ignored", 63, 2.0, 2, True, "subsample"),
            ("l2_single", 50, 1.5, None, False, 2),
            ("long", 1000, 4.0, 7, False, None)]
    for name, m, nw, kmax, sym, norm in rows:
        w, r = ss.windows.dpss(m, nw, Kmax=kmax, sym=sym, norm=norm, return_ratios=True)
        c = fix.case(name).op("DPSS")
        c.word("M", m).word("KMAX", -1 if kmax is None else kmax).word("SYM", int(sym)).word("NORM", NORM[norm])
        c.word("RATIOS", 1).float("NW", nw)
        c.output(np.atleast_2d(w), 1, 1e-9, 1e-11).output(np.atleast_1d(r), 1, 1e-9, 1e-12)
        c.why("float64 on both sides; LAPACK's stebz/stein and the ratios' FFT round differently from the bisection, "
              "inverse iteration and direct lag sums (signal/dpss.mojo), well inside 1e-9")
    c = fix.case("nw_too_large").op("DPSS").word("M", 16).word("KMAX", 2).word("SYM", 1).word("NORM", -1)
    c.word("RATIOS", 0).float("NW", 8.0).refuse("ValueError: NW must be less than M/2.")
    c = fix.case("kmax_too_large").op("DPSS").word("M", 16).word("KMAX", 17).word("SYM", 1).word("NORM", -1)
    c.word("RATIOS", 0).float("NW", 2.0).refuse("ValueError: Kmax must be greater than 0 and less than M")
    return fix


def mt_case(fix, name, x, sfreq, fmin, fmax, bw, adaptive, low_bias, normalization, output):
    c = fix.case(name).op("MULTITAPER")
    s, t = x.shape
    c.word("S", s).word("T", t).word("ADAPTIVE", int(adaptive)).word("LOW_BIAS", int(low_bias))
    c.word("NORMALIZATION", 0 if normalization == "length" else 1).word("OUTPUT", 0 if output == "power" else 1)
    c.word("REMOVE_DC", 1).word("MAX_ITER", 150).word("HAS_BW", int(bw is not None))
    c.float("SFREQ", sfreq).float("FMIN", fmin).float("FMAX", fmax).float("BW", bw if bw is not None else -1.0)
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
    mt_case(fix, "complex", f32(eeg[:2, :256]).astype(np.float32), 250.0, 5.0, 30.0, 3.0, False, True, "length",
            "complex")
    mt_case(fix, "odd_no_low_bias", f32(r.normal(size=(2, 301))).astype(np.float32), 100.0, 0.0, np.inf, 6.0, False,
            False, "length", "power")
    c = fix.case("half_bandwidth_too_small").op("MULTITAPER").word("S", 1).word("T", 100).word("ADAPTIVE", 0)
    c.word("LOW_BIAS", 1).word("NORMALIZATION", 0).word("OUTPUT", 0).word("REMOVE_DC", 1).word("MAX_ITER", 150)
    c.word("HAS_BW", 1).float("SFREQ", 100.0).float("FMIN", 0.0).float("FMAX", np.inf).float("BW", 0.5)
    c.input(np.zeros((1, 100), dtype=np.float32), 0)
    c.refuse("ValueError: bandwidth value 0.5 yields a normalized half-bandwidth of 0.25 < 0.5, use a value of at "
             "least 1.0")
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
    ls_case(fix, "cycles_unit", x, y, np.linspace(0.01, 0.6, 200), w, False, "normalize", True, 1)
    xl = 59000.0 + np.sort(r.uniform(0.0, 300.0, 80))
    yl = np.cos(2 * np.pi * 0.11 * xl) + 0.1 * r.normal(size=xl.size)
    ls_case(fix, "large_times_cycles", xl, yl, np.linspace(0.02, 0.5, 400), None, False, "normalize", True, 1)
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
    power = np.array([0.05, 0.1, 0.2, 0.3, 0.45, 0.6])
    for method in ("baluev", "davies", "naive", "single"):
        for name, err in (("", None), ("_dy", dy)):
            ls = LombScargle(x, y, err, normalization="standard")
            want = ls.false_alarm_probability(power, method=method, maximum_frequency=2.0)
            c = fix.case(method + name).op("FAP").word("N", x.size).word("P", power.size).word("UNIT", 1)
            c.word("METHOD", FAP[method]).word("HAS_DY", int(err is not None)).float("FMAX", 2.0)
            c.input64(x, 0).input64(power, 0).input64(err if err is not None else [1.0], 0)
            c.output(want, 1, 1e-8, 1e-14).why("float64; lgamma, exp and pow through the portable float64 seams")
    return fix


BUILDERS = [gen_dpss, gen_multitaper, gen_lombscargle, gen_model, gen_fap]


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
