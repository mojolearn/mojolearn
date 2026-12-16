# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's public training step (lane p090n-step, 2026-12-01): a step request equals the same batch of a fit,
loss_and_grads followed by apply_gradients equals a step, the step mark leaves the fit's words as they were, and the
training-mode forward of a model without dropout is the predict's output. The fixtures are in
`sequential_step_suite.mojo`. The host column: the independent fixtures across host cores, each on its own HostExec.
The device column: in order on one DeviceExec (they share the one device and its queue)."""
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, check_cases_serial, CPU_COLUMN_BUILD
from checks.native_tests.sequential_step_suite import SEQUENTIAL_STEP_CASES, fixture


def test_sequential_step() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_fixture(unit: Int) raises:
            var ex = HostExec()
            fixture(ex, unit)
        check_cases("sequential_step", SEQUENTIAL_STEP_CASES, host_fixture)
    else:
        var ex = DeviceExec()
        def device_fixture(unit: Int) raises {mut ex}:
            fixture(ex, unit)
        check_cases_serial("sequential_step", SEQUENTIAL_STEP_CASES, device_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
