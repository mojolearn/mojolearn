# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The standalone wrapper of optimize/checks/optimize_suite.mojo (lane nf-lpqp).

    tools/with_identical_mode.sh pixi run mojo run -I . -D MOJOLEARN_COLUMN_CPU optimize/checks/optimize_check.mojo
    tools/with_identical_mode.sh pixi run mojo run -I . optimize/checks/optimize_check.mojo      (a GPU box)
"""
from std.testing import TestSuite
from optimize.checks.optimize_suite import run_checks


def test_optimize() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
