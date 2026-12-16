# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The causal family's native checks as TestSuite tests (lane nf-causal, 2026-12-01): each test runs one suite
module's `run_checks()`. causal/REGISTRATION.md asks the integrator to place this wrapper at
checks/native_tests/causal_check.mojo, where the native-check runner discovers it.

    tools/with_identical_mode.sh pixi run mojo run -D MOJOLEARN_COLUMN_CPU -I . causal/checks/causal_check_main.mojo
"""
from std.testing import TestSuite
from causal.checks.ipw_check import run_checks as ipw_checks
from causal.checks.dr_check import run_checks as dr_checks
from causal.checks.match_check import run_checks as match_checks
from causal.checks.uplift_check import run_checks as uplift_checks


def test_ipw() raises:
    ipw_checks()


def test_dr() raises:
    dr_checks()


def test_match() raises:
    match_checks()


def test_uplift() raises:
    uplift_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
