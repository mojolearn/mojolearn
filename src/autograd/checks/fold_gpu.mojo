# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from sequence.exec_device import DeviceExec
from autograd.checks.fold_cases import run_fold_cases


def run_checks() raises:
    var ex = DeviceExec()
    run_fold_cases(ex)
