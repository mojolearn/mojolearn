# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from sequence.exec import HostExec
from autograd.checks.lossblock_cases import run_lossblock_cases


def run_checks() raises:
    var ex = HostExec()
    run_lossblock_cases(ex)
