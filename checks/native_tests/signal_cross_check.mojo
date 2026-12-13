# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The cross-spectral, time-frequency, jackknife and covariance functions' analytic checks on the host column (lane
new-csp, 2026-12-06): the checks are signal/checks/cross_suite.mojo (its module note derives each expectation)."""
from std.testing import TestSuite
from signal.checks.cross_suite import (
    check_coherence_identical, check_csd_hermitian, check_tfr_tone, check_jackknife, check_covariances,
)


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
