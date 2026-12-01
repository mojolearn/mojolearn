# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Lane nf-conformal (2026-12-01): the conformal family's native checks (conformal/checks/conformal_suite.mojo):
the pinned ranks, the order statistic, split conformal regression and classification (LAC, APS, RAPS), the metrics,
the fixed-order sum, the folds, CV+ / jackknife+, conformalized quantile regression and adaptive conformal
inference, each against a hand-solved case or an invariant.

THE INTEGRATOR MOVES THIS FILE to checks/native_tests/conformal.mojo (conformal/REGISTRATION.md): the testsuite
runner (tools/ops/native_testsuite.sh) compiles the files of that directory.
"""
from std.testing import TestSuite
from conformal.checks.conformal_suite import run_checks


def test_conformal() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
