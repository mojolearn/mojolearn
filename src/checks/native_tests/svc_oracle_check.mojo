# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The SVC and SVR host gates (svm/svc_main.mojo `run_checks("oracle")`: the oracle's KKT, accuracy, objective and
float32-against-float64 gates, and the epsilon-SVR gates; no device).

Registered by lane w50-core (2026-12-12; wave50-cross.md T2, w48-finish open doubt 1): svc_main was a main() that
only a pixi task ran and no plan did. Host column: `run_host_checks` reaches no device function (w51-native, job 0105:
`run_checks("oracle")` kept the device gates reachable through its runtime mode string and the CPU build refused their
kernels, "target 'unknown' is not supported by this build").
"""
from std.testing import TestSuite
from svm.svc_main import run_host_checks


def test_svc_oracle_gates() raises:
    run_host_checks(String("oracle"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
