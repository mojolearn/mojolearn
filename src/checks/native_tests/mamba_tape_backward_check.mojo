# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its words must have the stored digests of the identical kernels
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The tape-assembled Mamba-1 / Mamba-2 backward against its stored digests and the Mamba-1 host oracle
(mamba/checks/mamba_tape_backward_check.mojo; the digests file is repository-relative, the runners run from the
checkout root).

Registered by lane w50-core (2026-12-12; wave50-cross.md T2, w48-finish open doubt 1): the family file was a main()
that only the pixi task check-mamba-tape-backward ran and no plan did. Its main() is now `run_checks()` there; this
file is its one TestSuite entry. Device column: it opens a DeviceContext.
"""
from std.testing import TestSuite
from mamba.checks.mamba_tape_backward_check import run_checks


def test_mamba_tape_backward() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
