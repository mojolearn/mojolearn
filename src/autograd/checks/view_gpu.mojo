# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from sequence.exec_device import DeviceExec
from autograd.checks.view_cases import run_view_checks


def run_checks() raises:
    var ex = DeviceExec()
    run_view_checks(ex)
