# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from sequence.exec import HostExec
from autograd.checks.embedding_cases import run_embedding_checks


def run_checks() raises:
    var ex = HostExec()
    run_embedding_checks(ex)
