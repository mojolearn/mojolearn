# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Non-finite UMAP hyperparameters refuse before numerical work (umap/checks/finite_params_check.mojo): 24 cases.

Registered by lane w48-finish (2026-12-12): the family file was a main() that only the pixi task
check-umap-finite-params ran and no plan did. Its main() is now `run_checks()` there; this file is its one TestSuite
entry. Host column: parameter admission only.
"""
from std.testing import TestSuite
from umap.checks.finite_params_check import run_checks


def test_umap_finite_params() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
