# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The PDE family's native check (lane nf-pde, 2026-12-01): the suite pde/checks/pde_suite.mojo on this binary's
column. Lands as checks/native_tests/pde_check.mojo (pde/REGISTRATION.md); the suite stays importable because this
file alone holds `main()`."""
from std.testing import TestSuite
from pde.checks.pde_suite import run_checks


def test_pde() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
