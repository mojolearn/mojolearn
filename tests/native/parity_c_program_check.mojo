# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Captured programs, custom operations, checkpoints, scans, the projected LSTM program and ONNX import at the core's
boundary (lane checks-c): the standalone wrapper of checks/native_tests/parity_c_program_suite.mojo (its module note
names each check, its reference and the old tests)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_program import (
    check_round_trips, check_pool_scan_custom, check_create_graph, check_custom_op, check_checkpoint, check_scan,
    check_projected_lstm, check_mask_kinds, check_onnx_import,
)


def test_round_trips() raises:
    check_round_trips()


def test_pool_scan_custom() raises:
    check_pool_scan_custom()


def test_create_graph() raises:
    check_create_graph()


def test_custom_op() raises:
    check_custom_op()


def test_checkpoint() raises:
    check_checkpoint()


def test_scan() raises:
    check_scan()


def test_projected_lstm() raises:
    check_projected_lstm()


def test_mask_kinds() raises:
    check_mask_kinds()


def test_onnx_import() raises:
    check_onnx_import()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
