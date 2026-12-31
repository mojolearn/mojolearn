# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`catalog/checks/catalog_suite.mojo` as one TestSuite test: the catalog's files by their columns' names, the order of equal scores,
the index kept for the process, and whether a catalog and a library are of one build."""
from std.testing import TestSuite
from catalog.checks.catalog_suite import run_checks


def test_catalog_reader() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
