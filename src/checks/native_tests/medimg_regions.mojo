# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The standalone wrapper of medimg/checks/region_suite.mojo:

    pixi run check-native-cpu medimg_regions      (pixi run check-native-gpu medimg_regions on a GPU box)
"""
from std.testing import TestSuite
from medimg.checks.region_suite import run_checks


def test_medimg_regions() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
