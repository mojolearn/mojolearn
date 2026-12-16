# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The autograd model import cases and the MLP cases on the device executor (device column only: both suites need a
GPU, as their old mains did).

Registered by lane w47-orphans (2026-12-12): `autograd/checks/import_gpu.mojo` and `mlp_gpu.mojo` were standalone
main()s that no plan, pixi task, workflow or tools script ran. Their bodies are the tests below; the two mains are
deleted.
"""
from std.testing import TestSuite
from sequence.exec_device import DeviceExec
from autograd.checks.import_cases import run_import_checks
from autograd.checks.mlp_cases import run_mlp_cases
from autograd.profile import ag_profile_on, ag_profile_report


def test_import() raises:
    var ex = DeviceExec()
    run_import_checks(ex)


def test_mlp() raises:
    var ex = DeviceExec()
    run_mlp_cases(ex)
    # MOJOLEARN_AG_PROFILE=1 (counts) or 2 (host-clock times between syncs)
    if ag_profile_on():
        ex.sync()
        print(ag_profile_report())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
