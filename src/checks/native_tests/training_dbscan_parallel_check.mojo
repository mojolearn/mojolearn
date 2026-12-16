# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The one native check of `dbscan/checks/dbscan_parallel_check.mojo`: its `run_checks()` as one test.

Device column only (`# native-check: gpu`): the suite needs a GPU, so the CPU column never builds this file.
"""
from std.testing import TestSuite
# lane seams (2026-12-10): the check moved unchanged from training/checks/ beside the DBSCAN checks it runs (its only
# imports; layer-seq-audit.md's test-only neural -> cluster edge)
from dbscan.checks.dbscan_parallel_check import run_checks


# Registered by lane fx-checks-orphans (2026-11-18): `training/checks/dbscan_parallel_check.mojo` was a
# standalone main() that no pixi task, workflow, development group or tools
# script ran. Its main() is now `run_checks()` there; this is its one entry
def test_run_checks() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
