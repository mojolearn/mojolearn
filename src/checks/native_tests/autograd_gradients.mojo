# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The autograd tape's gradient, lifecycle and higher-order checks on this column's executor (the host executor in the
host column, the device executor in the device column).

Registered by lane w47-orphans (2026-12-12): `autograd/checks/cpu.mojo`, `gpu.mojo`, `higher_cpu.mojo` and
`higher_gpu.mojo` were standalone main()s that no plan, pixi task, workflow or tools script ran. Their bodies (one
executor, the case runners) are the tests below, one file for both columns; the four mains are deleted.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from autograd.checks.gradients import run_gradient_checks
from autograd.checks.lifecycle import run_lifecycle_checks
from autograd.checks.higher import run_higher_checks
from autograd.checks.wide_adjoints import run_wide_adjoints  # (audit w1478a)


def test_gradients_then_lifecycle() raises:
    # one executor for both, in this order (as the old mains ran them)
    comptime if CPU_COLUMN_BUILD:
        var ex = HostExec()
        run_gradient_checks(ex)
        run_lifecycle_checks(ex)
    else:
        var ex = DeviceExec()
        run_gradient_checks(ex)
        run_lifecycle_checks(ex)


def test_higher() raises:
    comptime if CPU_COLUMN_BUILD:
        var ex = HostExec()
        run_higher_checks(ex)
    else:
        var ex = DeviceExec()
        run_higher_checks(ex)


def test_wide_adjoints() raises:
    comptime if CPU_COLUMN_BUILD:
        var ex = HostExec()
        run_wide_adjoints(ex)
    else:
        var ex = DeviceExec()
        run_wide_adjoints(ex)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
