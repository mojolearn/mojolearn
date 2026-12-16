# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The packed-bin projection oracle and prepared/training agreement (gbdt/checks/feature_sampling_check.mojo).

Registered by lane w47-orphans (2026-12-12): the family file was a standalone main() that no plan, pixi task, workflow
or tools script ran. Its main() is now `run_checks()` there; this file is its one TestSuite entry. Device column only:
the suite needs a GPU.
"""
from std.testing import TestSuite
from gbdt.checks.feature_sampling_check import run_checks


def test_feature_sampling() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
