# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Cholesky family's gates (cholesky/checks/cholesky_check.mojo): the factor and the solves. Its fault
arms are the patches of cholesky/checks/sabotage/ (tools/identity_lanes/linear.checks).

Registered by lane w50-core (2026-12-12; wave50-cross.md T2, w48-finish open doubt 1): the family file was a main()
that only the pixi task check-cholesky ran and no plan did. Its main() is now `run_checks()` there; this file is its
one TestSuite entry. Device column: the gates open a DeviceContext (the identity card, MOJOLEARN_IDENTITY_TRACE, is
optional and falls back to the scratch path).
"""
from std.testing import TestSuite
from cholesky.checks.cholesky_check import run_checks


def test_cholesky() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
