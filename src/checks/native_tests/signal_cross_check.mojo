# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The cross-spectral, time-frequency, jackknife and covariance functions' analytic checks on the host column (lane
new-csp, 2026-12-06): the checks are signal/checks/cross_suite.mojo (its module note derives each expectation)."""
from std.testing import TestSuite
from signal.checks.cross_suite import (
    check_coherence_identical, check_csd_hermitian, check_tfr_tone, check_jackknife, check_covariances,
    check_tfr_complex_and_decim, check_tfr_wavelet_length, check_csd_nfft_adaptive,
)
# lane w48-finish: the suite's run_checks() runs eight cases; this entry ran five, so the three added to the suite later
# (complex output and decimation, wavelet length, the adaptive nfft of the CSD) ran in no plan. One test each now.


def test_coherence_of_a_signal_with_itself() raises:
    check_coherence_identical()


def test_csd_hermitian() raises:
    check_csd_hermitian()


def test_tfr_tone_peaks_at_its_frequency() raises:
    check_tfr_tone()


def test_jackknife_interval() raises:
    check_jackknife()


def test_covariances() raises:
    check_covariances()


def test_tfr_complex_output_and_decimation() raises:
    check_tfr_complex_and_decim()


def test_tfr_wavelet_length() raises:
    check_tfr_wavelet_length()


def test_csd_adaptive_nfft() raises:
    check_csd_nfft_adaptive()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
