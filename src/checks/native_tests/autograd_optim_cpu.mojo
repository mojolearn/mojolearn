# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from std.testing import TestSuite
from autograd.checks.optim_cpu import run_checks


# Registered by lane fx-checks-orphans (2026-11-18): `autograd/checks/optim_cpu.mojo` was a
# standalone main() that no pixi task, workflow, development group or tools
# script ran. Its main() is now `run_checks()` there; this file is its one
# TestSuite entry.
# Host column (audit lane w130a, 2026-12-14; was "device column only: the suite needs a GPU"): run_checks runs
# run_optim_cases on sequence.exec HostExec alone (autograd/checks/optim_cpu.mojo:208-210) and opens no device, the
# same executor autograd_data_cpu runs green on the cpu column; marked gpu it ran in no bundle's CPU run.
def test_optim_cpu() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
