# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The mixed-models family on the host column (lane nf-mixed, 2026-12-01): the TestSuite wrapper of
mixedmodels/checks/mixedmodels_cases.mojo (its docstring lists every check and its reference). The integrator places
this file at checks/native_tests/mixedmodels_check.mojo (mixedmodels/REGISTRATION.md), where the native-check runner
finds it.
"""
from std.testing import TestSuite
from mixedmodels.checks.mixedmodels_cases import run_gee_checks, run_lmm_checks, run_glmm_checks


def test_gee() raises:
    run_gee_checks()


def test_lmm() raises:
    run_lmm_checks()


def test_glmm() raises:
    run_glmm_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
