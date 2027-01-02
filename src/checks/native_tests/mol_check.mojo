# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mol/checks/mol_suite.mojo` as one TestSuite test: the ghosts of every boundary condition, the weights of equal and unequal spacing and
the places of a second derivative, by hand."""
from std.testing import TestSuite
from mol.checks.mol_suite import run_checks


def test_mol_bodies() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
