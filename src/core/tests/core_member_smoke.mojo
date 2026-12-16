# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE WITH NO PYTHON: the Mojo-only executable of core/tests/member_smoke_suite.mojo (its module note: the
StandardScaler and KMeans member entries called directly on the host column, the schema reader's cases, the sparse
admission and the presented labels). The cases live in the suite so the registered entry
checks/native_tests/core_member_smoke_cases.mojo runs them in the CPU plan; this driver stays the program that
tools/ops/core_only_build.sh compiles alone (no Python adapter in the closure) and that the release fault arms
(tools/identity_lanes/native_faults.checks) run. Build and run (from the repository root, the CPU column's defines):

    pixi run mojo build -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I src -I . \
        -o build/core-only/core_member_smoke src/core/tests/core_member_smoke.mojo
    env -i PATH=/usr/bin:/bin build/core-only/core_member_smoke

It prints `core_member_smoke: PASS` and exits 0, or raises with the failed claim.
"""
from core.tests.member_smoke_suite import run_checks


def main() raises:
    run_checks()
    print("core_member_smoke: PASS")
