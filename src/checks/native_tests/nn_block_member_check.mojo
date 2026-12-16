# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/nn_block_member_check_suite.mojo` as one TestSuite test: the NN_BLOCK member's fresh forward,
carried state and decode session on the host column agree bit for bit (identical) on a light Mamba1Block."""
from std.testing import TestSuite
from checks.native_tests.nn_block_member_check_suite import run_checks


def test_nn_block_member_check() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
