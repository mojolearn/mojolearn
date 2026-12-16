# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The spectral estimators' analytic checks on the host column (lane new-signal, 2026-12-06): the checks are
signal/checks/spectral_suite.mojo (its module note derives each expectation); one test each here."""
from std.testing import TestSuite
from signal.checks.spectral_suite import (
    check_dpss, check_get_window_dpss, check_multitaper, check_ftest, check_lombscargle, check_fap,
    check_multitaper_adaptive, check_multitaper_complex, check_ftest_scale, check_lombscargle_weights_and_tau,
    check_fap_tails,
)


def test_dpss() raises:
    check_dpss()


def test_get_window_dpss() raises:
    check_get_window_dpss()


def test_multitaper() raises:
    check_multitaper()


def test_ftest() raises:
    check_ftest()


def test_lombscargle() raises:
    check_lombscargle()


def test_fap() raises:
    check_fap()


def test_multitaper_adaptive() raises:
    check_multitaper_adaptive()


def test_multitaper_complex() raises:
    check_multitaper_complex()


def test_ftest_scale() raises:
    check_ftest_scale()


def test_lombscargle_weights_and_tau() raises:
    check_lombscargle_weights_and_tau()


def test_fap_tails() raises:
    check_fap_tails()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
