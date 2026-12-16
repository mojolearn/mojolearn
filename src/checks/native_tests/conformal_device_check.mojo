# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The TestSuite entry of conformal/checks/conformal_device_suite.mojo (lane cov-nf-c-gpu-conformal, 2026-12-01):
device versus host words in the device column, the host side as a smoke in the host column.

(Lane w47-orphans, 2026-12-12: was the standalone main() conformal/checks/conformal_device_check.mojo, which no plan
ran; moved here with git mv and registered in both columns.)
"""
from std.testing import TestSuite
from conformal.checks.conformal_device_suite import run_checks


def test_conformal_device_column() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
