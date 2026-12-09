# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The parity_a public suites as TestSuite tests (lane checks-a, 2026-12-09): one test per family suite, each
suite's docstring states its cases and their references. ONE binary for all of them: every suite reaches the core
through the Mojo API (mojo_api/member.mojo, mojo_api/functions.mojo), which links the whole core, so one file per
family would build that image once per family."""
from std.testing import TestSuite
from checks.native_tests.parity_a_device_check_suite import run_checks as device_checks


def test_device_boundary() raises:
    device_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
