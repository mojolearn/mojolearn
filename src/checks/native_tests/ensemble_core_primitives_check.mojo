# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One TestSuite check over `ensemble.checks.core_primitives_check.run_checks()`: the block reduce, the block scan and
the scan by key of the forest's node split and histogram kernels, cell for cell against host tallies."""
from std.testing import TestSuite
from ensemble.checks.core_primitives_check import run_checks


def test_core_primitives_check() raises:
    """`ensemble/checks/core_primitives_check.mojo`, whole."""
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
