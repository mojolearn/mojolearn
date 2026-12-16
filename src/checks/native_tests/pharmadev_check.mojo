# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The drug-development family's native checks on the host column (lane nf-pharmadev, 2026-12-01). The TestSuite
wrapper of the suite modules in pharmadev/checks/ (a module with `main` cannot be imported, so the bodies live in the
suites). The integrator places this file at checks/native_tests/pharmadev_check.mojo, where
tools/ops/native_testsuite.sh finds checks (pharmadev/REGISTRATION.md)."""
from std.testing import TestSuite
from pharmadev.checks.nca_suite import run_checks as nca_run_checks
from pharmadev.checks.drc_suite import run_checks as drc_run_checks
from pharmadev.checks.pbpk_suite import run_checks as pbpk_run_checks
from pharmadev.checks.be_suite import run_checks as be_run_checks


def test_nca_and_bioequivalence() raises:
    nca_run_checks()


def test_dose_response() raises:
    drc_run_checks()


def test_pbpk() raises:
    pbpk_run_checks()


def test_bioequivalence_columns() raises:
    be_run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
