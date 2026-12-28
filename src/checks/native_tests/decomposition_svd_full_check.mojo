# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device-column entry of `decomposition/checks/svd_full_check.mojo` (PCA's svd_solver='full': the QR, the one-sided
Jacobi, the basis, the refusals, each gate with the broken kernels of `decomposition/checks/svd_sabotage.mojo` it must
tell from the shipped ones): its `run_checks()` as one test. The suite needs a GPU, so a host-column build never
instantiates it."""
from std.sys.compile import is_defined
from std.testing import TestSuite
from decomposition.checks.svd_full_check import run_checks


# Registered by lane w1075 (2026-12-28): the gates had no main and no caller, only their fixture's generator was read
# (checks/fixture_rng_gate.mojo). This is their one entry, as decomposition_variance_identity_check.mojo is its sibling's.
def test_svd_full() raises:
    comptime if not is_defined["MOJOLEARN_COLUMN_CPU"]():
        run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
