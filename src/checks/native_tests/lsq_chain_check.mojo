# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`optimize/checks/chain_suite.mojo`, one test a check: least squares of a chain of blocks with a common border, eliminated by pairs."""
from std.testing import TestSuite
from optimize.checks.chain_suite import (
    check_chain_memory, check_chain_normal_equations, check_chain_saddle, check_chain_square, check_chain_three_segments,
)


def test_chain_three_segments() raises:
    check_chain_three_segments()


def test_chain_normal_equations() raises:
    check_chain_normal_equations()


def test_chain_square() raises:
    check_chain_square()


def test_chain_saddle() raises:
    check_chain_saddle()


def test_chain_memory() raises:
    check_chain_memory()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
