# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from sequence.exec import HostExec
from autograd.checks.order_cases import run_order_checks


def run_checks() raises:
    var ex = HostExec()
    run_order_checks(ex)
