# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The resampling family's gates (resample/checks/resample_check.mojo): refusals, the positional index map, batch
invariance, prefix stability, the bootstrap against its oracle and known answer, the statistic arms, the percentile
interval and the permutation tests.

Registered by lane w50-core (2026-12-12; wave50-cross.md T2, w48-finish open doubt 1): the family file was a main()
that only the pixi task check-resample ran and no plan did. Its main() is now `run_checks()` there; this file is its
one TestSuite entry. Device column: the gates open a DeviceContext.
"""
from std.testing import TestSuite
from resample.checks.resample_check import run_checks


def test_resample() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
