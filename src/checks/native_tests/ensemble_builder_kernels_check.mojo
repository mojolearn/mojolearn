# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from std.testing import TestSuite
from ensemble.checks.builder_kernels_check import run_checks


def test_builder_kernels_check() raises:
    """`ensemble/checks/builder_kernels_check.mojo`, whole."""
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
