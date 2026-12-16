# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from std.testing import TestSuite
from mamba.checks.mamba3_s17_tail_tree_check import run_checks


# Registered by lane fx-checks-orphans (2026-11-18): `mamba/checks/mamba3_s17_tail_tree_check.mojo` was a
# standalone main() that no pixi task, workflow, development group or tools
# script ran. Its main() is now `run_checks()` there; this file is its one
# TestSuite entry.
# Host column only (lane w73-mamba-tail, 2026-12-14; it was registered `gpu` by mistake): the check is the HOST
# column's S17 tail (its own docstring: "No GPU"; a CPU DeviceContext and the operands kernel's cell called in a
# loop). The cell adds the chunk-end tail only where `M3_S17_TAIL_SHARED` is false, i.e. on the host column
# (autograd/kernels/mamba3.mojo: `M3_S17_TAIL_SHARED = not HOST_COLUMN`); on a device build the tail is the separate
# `mamba3_s17_tail_tree_kernel`, which this check does not launch, so a device build of it missed the tail on every
# chunk-end token with a carried state (GPU job nvc1-0003: cells 6, 7, 14, 15 of tokens 3 and 7) and failed by design.
def test_mamba3_s17_tail_tree_check() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
