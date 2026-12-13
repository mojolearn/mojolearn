#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The oracle fixtures of the cross-spectral, time-frequency, jackknife and covariance functions (lane new-csp,
2026-12-06): checks/oracle_fixtures/signal_cross/, one file per public function, written ONCE, offline, from the
reference libraries; the Mojo check checks/native_tests/oracle_signal_cross.mojo compares the host column's runners
(signal/host/cross_entry_host.mojo) to them. A TESTING TOOL: never product code, never run by a test or the product.

References (each file's `reference` line carries the version): mne.time_frequency.csd_array_multitaper and
tfr_array_multitaper (MNE); the coherence |S_ij| / sqrt(S_ii S_jj) of MNE's CSD (mne-connectivity's 'coh' over the
same CSD); nitime.utils.jackknifed_sdf_variance on the multitaper spectra (nitime); pyriemann.utils.covariance.
covariances (pyriemann).

The words (the check maps them onto the entry's request, signal/cross_entry.mojo):
  CSD / COH       E, C, T (input 0: X, float32 E x C x T), LOW_BIAS; floats SFREQ, FMIN, FMAX, BW (-1 None);
                  outputs slot 0 the real part (CSD) or the coherence, [slot 1 the imaginary part,] then the freqs
  TFR             E, C, T, F, OUTPUT (2 power, 3 avg_power, 4 itc), ZERO_MEAN; floats SFREQ, TB, NCYC; in64 0
                  the freqs; output slot 0
  JK              S, T, LOW_BIAS; floats SFREQ, BW; output slot 0 the jackknife variance of log PSD
  COVS            E, C, T, EST (0 scm, 1 cov, 2 lwf, 3 oas, 4 corr); output slot 0

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal_cross.py --write
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import mne
from mne.time_frequency import csd_array_multitaper, tfr_array_multitaper
from mne.time_frequency.multitaper import dpss_windows, _mt_spectra
import nitime
from nitime.utils import jackknifed_sdf_variance
import pyriemann
from pyriemann.utils.covariance import covariances

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "signal_cross"
SEED = 20261206
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal_cross.py --write"
MNE = f"mne {mne.__version__}"
EST = {"scm": 0, "cov": 1, "lwf": 2, "oas": 3, "corr": 4}
TFR = {"power": 2, "avg_power": 3, "itc": 4}
WHY = "MNE / nitime / pyriemann in float64, Mojolearn in float32 (the tapered spectra, the sums over epochs and " \
      "tapers, the convolutions): agreement to float32's accumulated rounding"


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn.signal." + name, reference, call, REGEN)


def gen_csd(coherence=False):
    name = "coherence_multitaper" if coherence else "csd_array_multitaper"
    fix = fx(name, f"{MNE} mne.time_frequency.csd_array_multitaper(X, sfreq, fmin, fmax, bandwidth, low_bias)"
             + (": |S_ij| / sqrt(S_ii S_jj)" if coherence else ""), f"mojolearn.signal.{name}(X, sfreq, ...)")
    r = rng(name)
    for case, (e, c, t, sfreq, fmin, fmax, bw, low_bias) in {
            "default": (4, 3, 128, 128.0, 0.0, np.inf, None, True),
            "band_bw": (6, 4, 200, 250.0, 8.0, 30.0, 4.0, True),
            "no_low_bias": (3, 2, 100, 100.0, 1.0, 40.0, 3.0, False)}.items():
        x = f32(r.normal(size=(e, c, t)))
        csd = csd_array_multitaper(x, sfreq, fmin=fmin, fmax=fmax, bandwidth=bw, low_bias=low_bias, verbose=False)
        freqs = np.asarray(csd.frequencies)
        mats = np.array([csd.get_data(frequency=f) for f in freqs])  # (F, C, C) complex
        cs = fix.case(case).op("COH" if coherence else "CSD").word("E", e).word("C", c).word("T", t)
        cs.word("LOW_BIAS", int(low_bias)).float("SFREQ", sfreq).float("FMIN", fmin)
        cs.float("FMAX", 1e308 if not np.isfinite(fmax) else fmax).float("BW", -1.0 if bw is None else bw)
        cs.input(x, 1)
        if coherence:
            d = np.sqrt(np.abs(np.einsum("fii->fi", mats)))
            coh = np.abs(mats) / (d[:, :, None] * d[:, None, :])
            cs.output(coh, 1, 1e-4, 1e-6)
        else:
            cs.output(mats.real, 1, 1e-4, 1e-7).output(mats.imag, 1, 1e-4, 1e-7)
        cs.output(freqs, 1, 1e-12, 1e-12).why(WHY)
    return fix


def gen_coh():
    return gen_csd(True)


def gen_tfr():
    fix = fx("tfr_array_multitaper", f"{MNE} mne.time_frequency.tfr_array_multitaper(data, sfreq, freqs, n_cycles, "
             "zero_mean, time_bandwidth, output)", "mojolearn.signal.tfr_array_multitaper(...)")
    r = rng("tfr")
    sfreq, t = 100.0, 300
    tt = np.arange(t) / sfreq
    for case, (output, zero_mean, tb, ncyc, freqs) in {
            "power": ("power", True, 4.0, 7.0, [8.0, 10.0, 12.0, 20.0]),
            "avg_power": ("avg_power", True, 3.0, 5.0, [6.0, 15.0]),
            "itc_no_zero_mean": ("itc", False, 4.0, 6.0, [10.0, 25.0])}.items():
        e, c = 3, 2
        x = r.normal(size=(e, c, t)) * 0.3 + np.cos(2 * np.pi * 10.0 * tt)[None, None, :]
        x = f32(x)
        want = tfr_array_multitaper(x, sfreq, np.array(freqs), n_cycles=ncyc, zero_mean=zero_mean,
                                    time_bandwidth=tb, output=output, verbose=False)
        cs = fix.case(case).op("TFR").word("E", e).word("C", c).word("T", t).word("F", len(freqs))
        cs.word("OUTPUT", TFR[output]).word("ZERO_MEAN", int(zero_mean))
        cs.float("SFREQ", sfreq).float("TB", tb).float("NCYC", ncyc)
        cs.input(x, 1).input64(np.array(freqs), 1)
        cs.output(np.asarray(want), 1, 2e-4, 1e-6).why(WHY + "; MNE convolves by FFT, Mojolearn directly")
    return fix


def gen_jk():
    fix = fx("multitaper_jackknife", f"nitime {nitime.__version__} nitime.utils.jackknifed_sdf_variance("
             "spectra, eigvals, sides='onesided', adaptive=False) on MNE's tapered spectra (dpss_windows, "
             "_mt_spectra)", "mojolearn.signal.multitaper_jackknife(x, sfreq, bandwidth, low_bias)")
    r = rng("jk")
    for case, (s, t, sfreq, bw, low_bias) in {"default": (3, 128, 128.0, None, True),
                                               "bw_full": (2, 200, 200.0, 6.0, False)}.items():
        x = f32(r.normal(size=(s, t)))
        half_nbw = 4.0 if bw is None else bw * t / (2.0 * sfreq)
        dpss, eigvals = dpss_windows(t, half_nbw, int(2 * half_nbw), sym=False, low_bias=low_bias)
        x_mt, _ = _mt_spectra(x, dpss, sfreq)  # (s, K, F) with the DC / Nyquist words divided by sqrt(2)
        # nitime's onesided convention doubles every word but DC / Nyquist: MNE's halved words times 2 are the same
        var = np.array([jackknifed_sdf_variance(np.sqrt(2.0) * x_mt[i], eigvals, sides="twosided",
                                                adaptive=False) for i in range(s)])
        cs = fix.case(case).op("JK").word("S", s).word("T", t).word("LOW_BIAS", int(low_bias))
        cs.float("SFREQ", sfreq).float("BW", -1.0 if bw is None else bw).input(x, 1)
        cs.output(var, 1, 1e-3, 1e-6).why(WHY + "; the variance of a log is a difference of near-equal float32 logs")
    return fix


def gen_covs():
    fix = fx("covariances", f"pyriemann {pyriemann.__version__} pyriemann.utils.covariance.covariances(X, estimator)",
             "mojolearn.signal.covariances(X, estimator=...)")
    r = rng("covs")
    x = f32(r.normal(size=(5, 4, 60)) + 0.2)
    for est, code in EST.items():
        want = covariances(x.astype(np.float64), estimator=est)
        cs = fix.case(est).op("COVS").word("E", 5).word("C", 4).word("T", 60).word("EST", code).input(x, 1)
        cs.output(want, 1, 1e-5, 1e-6).why(WHY)
    return fix


BUILDERS = [gen_csd, gen_coh, gen_tfr, gen_jk, gen_covs]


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
    # each function's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
