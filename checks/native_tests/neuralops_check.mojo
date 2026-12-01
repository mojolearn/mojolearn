# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The neural-operator family's native check (lane nf-neural-ops, 2026-12-01): the suite
neuralops/checks/no_suite.mojo on this binary's column. Lands as checks/native_tests/neuralops_check.mojo
(neuralops/REGISTRATION.md); the suite stays importable because this file alone holds `main()`."""
from std.testing import TestSuite
from neuralops.checks.no_suite import run_checks


def test_neuralops() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
