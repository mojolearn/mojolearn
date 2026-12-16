# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP transform batch coupling on the host route: batch determinism (umap/checks/batch_determinism_check.mojo) and
the epoch-count cliff (umap/checks/batch_epoch_cliff_check.mojo).

Registered by lane w47-orphans (2026-12-12): both family files were standalone main()s that no plan ran
(checks/fixture_rng_gate.mojo imports only `_mix` from the first). Their main()s are now `run_checks()` there; this
file is their TestSuite entry. Host column: both run the CPU host route.
"""
from std.testing import TestSuite
from umap.checks.batch_determinism_check import run_checks as run_batch_determinism_checks
from umap.checks.batch_epoch_cliff_check import run_checks as run_epoch_cliff_checks


def test_batch_determinism() raises:
    run_batch_determinism_checks()


def test_epoch_cliff() raises:
    run_epoch_cliff_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
