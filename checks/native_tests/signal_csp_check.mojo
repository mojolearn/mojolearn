# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""CSP and SPoC's analytic checks on the host column (lane new-csp, 2026-12-06): the checks are
signal/checks/csp_suite.mojo (its module note derives each expectation); one test each here."""
from std.testing import TestSuite
from signal.checks.csp_suite import (
    check_two_classes, check_sources, check_three_classes, check_spoc, check_csp_space, check_rank,
)


def test_two_classes() raises:
    check_two_classes()


def test_sources_span() raises:
    check_sources()


def test_three_classes() raises:
    check_three_classes()


def test_spoc() raises:
    check_spoc()


def test_csp_space() raises:
    check_csp_space()


def test_rank() raises:
    check_rank()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
