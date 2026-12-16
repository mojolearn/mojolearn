# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The ball cover's canonical merge order: exact integer order, duplicates, ragged bounds, dense rows and grid.x scale
(neighbors/checks/rbc_canonical_merge_check.mojo).

Registered by lane w47-orphans (2026-12-12): the family file was a standalone main() that no plan, pixi task, workflow
or tools script ran. Its main() is now `run_checks()` there; this file is its one TestSuite entry (every case, not the
legacy-equality shortcut). Device column only: the suite needs a GPU.
"""
from std.testing import TestSuite
from neighbors.checks.rbc_canonical_merge_check import run_checks


def test_rbc_canonical_merge() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
