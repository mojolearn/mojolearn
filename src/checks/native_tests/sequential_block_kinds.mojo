# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's fused block layer kinds (lane p090n-kinds2, 2026-12-01): mamba1_block, mamba2_block, mamba3_block
and transformer_block give the block's own Session step op's output and gradients word for word, the tied
lm_head's table gradient matches finite differences, and moe gives MoEBlock's own forward and backward word for
word. The fixtures are in `sequential_block_kinds_suite.mojo`. Both columns run the six fixtures in order: each opens a recording session through the process-wide session table
(serial by nature, as `core_ops_session_blocks.mojo` says) beside the model's own executor."""
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from autograd.ops_api import ops_session_open, ops_session_close, OPS_HOST, OPS_DEVICE
from checks.native_tests.testsuite_cases import check_cases_serial, CPU_COLUMN_BUILD
from checks.native_tests.sequential_block_kinds_suite import SEQUENTIAL_BLOCK_KINDS_CASES, fixture


def test_sequential_block_kinds() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_fixture(unit: Int) raises:
            var ex = HostExec()
            var rid = ops_session_open[HostExec, OPS_HOST](HostExec(), True)
            try:
                fixture[HostExec, OPS_HOST](ex, rid, unit)
            except error:
                ops_session_close[HostExec, OPS_HOST](rid)
                raise error
            ops_session_close[HostExec, OPS_HOST](rid)
        check_cases_serial("sequential_block_kinds", SEQUENTIAL_BLOCK_KINDS_CASES, host_fixture)
    else:
        var ex = DeviceExec()
        def device_fixture(unit: Int) raises {mut ex}:
            var rid = ops_session_open[DeviceExec, OPS_DEVICE](DeviceExec(), True)
            try:
                fixture[DeviceExec, OPS_DEVICE](ex, rid, unit)
            except error:
                ops_session_close[DeviceExec, OPS_DEVICE](rid)
                raise error
            ops_session_close[DeviceExec, OPS_DEVICE](rid)
        check_cases_serial("sequential_block_kinds", SEQUENTIAL_BLOCK_KINDS_CASES, device_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
