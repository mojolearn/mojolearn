# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from std.testing import TestSuite
from mamba.checks.mamba3_s17_device_tail_check import run_checks


# Registered by lane w73a-mamba (2026-12-14; GPU job nvc1-0003): the device column's Mamba-3 backward S17 chunk-end
# tail (`mamba3_s17_tail_tree_kernel`, launched by `mamba3_backward_s17_operands_into`) against the shared float64
# reference on three chunks with a ragged last chunk, and against the host column's words for the same input. The host
# column's own form is mamba_mamba3_s17_tail_tree_check (`cpu`).
# Device column only: the suite opens a GPU DeviceContext and runs the device launches.
def test_mamba3_s17_device_tail_check() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
