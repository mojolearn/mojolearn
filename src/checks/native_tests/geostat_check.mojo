# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOST ONLY. The geostat family's closed-form checks (geostat/checks/geostat_suite.mojo, lane nf-kriging,
2026-12-01): the tree fold, the empirical variogram (line, directions, Cressie-Hawkins), the variogram models and
their fit, simple, ordinary, universal and local kriging, on the host column (geostat/run.mojo run_host).

    pixi run mojo run -I . geostat/checks/geostat_check.mojo
"""
from std.testing import TestSuite
from geostat.checks.geostat_suite import (
    check_tree_fold, check_variogram_line, check_variogram_directions, check_pair_range, check_models,
    check_fit_recovers, check_ordinary_exact_and_far, check_simple_far_and_nugget, check_universal_linear,
    check_local_equals_global,
)


def test_tree_fold() raises:
    check_tree_fold()


def test_variogram_line() raises:
    check_variogram_line()


def test_variogram_directions() raises:
    check_variogram_directions()


def test_pair_range() raises:
    check_pair_range()


def test_models() raises:
    check_models()


def test_fit_recovers() raises:
    check_fit_recovers()


def test_ordinary_exact_and_far() raises:
    check_ordinary_exact_and_far()


def test_simple_far_and_nugget() raises:
    check_simple_far_and_nugget()


def test_universal_linear() raises:
    check_universal_linear()


def test_local_equals_global() raises:
    check_local_equals_global()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
