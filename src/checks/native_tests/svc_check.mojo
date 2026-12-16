# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Every SVC and SVR gate (svm/svc_main.mojo `run_checks("all")`: the host gates, then the device gates against the
oracle, launch invariance, the refusals, the card's emission and the signed-zero ties).

Registered by lane w50-core (2026-12-12; wave50-cross.md T2, w48-finish open doubt 1): svc_main was a main() that
only a pixi task ran and no plan did. Device column: the device gates open a DeviceContext.
"""
from std.testing import TestSuite
from svm.svc_main import run_checks


def test_svc_gates() raises:
    run_checks(String("all"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
