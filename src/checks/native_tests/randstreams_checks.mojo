# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The standalone wrapper of randstreams/checks/randstreams_suite.mojo (a module with `main()` cannot be imported, so
the suite keeps `run_checks()` and this file only calls it). Run from the repository root:

    pixi run mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I . randstreams/checks/randstreams_main.mojo
"""
from std.testing import TestSuite
from randstreams.checks.randstreams_suite import run_checks


def test_randstreams() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
