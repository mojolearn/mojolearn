# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The standalone wrapper of medimg/checks/seg_suite.mojo (a module with `main()` cannot be imported, AGENTS.md
part 6):

    pixi run mojo run -I . -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU medimg/checks/seg_check.mojo
"""
from std.testing import TestSuite
from medimg.checks.seg_suite import run_checks


def test_medimg_seg() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
