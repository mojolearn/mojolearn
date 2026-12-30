# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The two CPU columns of the GP entry (gaussian_process/gp_native_provider.mojo `gp_native_v1`): the four GPC CPU
fixtures, fitted on the reference column and queried on the inference column for fixtures 2 and 3, as
gp_native_cpu_suite pairs them, one fixture per host core."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from gaussian_process.gp_native_api import GPDriver
from gaussian_process.gp_native_provider import gp_native_v1
from gaussian_process.gp_native_host import GPHostKernels
from gaussian_process.gp_native_host_infer import GPHostInferenceKernels
from checks.native_tests.gp_native_classifier_cases import GP_CLASSIFIER_CPU_FIXTURES, classifier_fixture
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases


# ---- The host column (was gp_entry_table_cpu_suite.mojo) ----
def _run_cpu() raises:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    def task(unit: Int) raises:
        var fit = GPDriver(gp_native_v1[GPHostKernels])
        var query = GPDriver(gp_native_v1[GPHostInferenceKernels]) if unit >= 2 else GPDriver(gp_native_v1[GPHostKernels])
        classifier_fixture(fit, query, unit, True)
    check_cases("gp_entry_table", GP_CLASSIFIER_CPU_FIXTURES, task)


def test_gp_entry_table() raises:
    _run_cpu()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
