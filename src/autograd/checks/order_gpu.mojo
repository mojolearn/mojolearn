# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from sequence.exec_device import DeviceExec
from autograd.checks.order_cases import run_order_checks


def run_checks() raises:
    var ex = DeviceExec()
    run_order_checks(ex)
