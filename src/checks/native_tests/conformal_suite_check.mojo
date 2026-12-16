# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Lane nf-conformal (2026-12-01): the conformal family's native checks (conformal/checks/conformal_suite.mojo):
the pinned ranks, the order statistic, split conformal regression and classification (LAC, APS, RAPS), the metrics,
the fixed-order sum, the folds, CV+ / jackknife+, conformalized quantile regression and adaptive conformal
inference, each against a hand-solved case or an invariant.

The file lives at checks/native_tests/conformal_suite_check.mojo (conformal/REGISTRATION.md): the testsuite runner
(tools/ops/native_testsuite.sh) compiles the files of that directory. Lane native-fix (2026-12-08): it was named
conformal.mojo, which made it the module `conformal` and failed to compile with "module 'conformal' cannot import
itself" (it imports the package conformal); a check file is never named like a package it imports.
"""
from std.testing import TestSuite
from conformal.checks.conformal_suite import run_checks


def test_conformal() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
