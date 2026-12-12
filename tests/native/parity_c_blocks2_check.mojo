# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The block remainder (Mamba2 / Mamba3 rows, Mamba2 step and dropout_backward refusals, recurrent options, MoEBlock,
the windowed ring, the TransformerBlock against its float64 reference with window and backward, AutoARIMA's search)
at the core's boundary (lane checks-c): the standalone wrapper of checks/native_tests/parity_c_blocks2_suite.mojo (its
module note names each check, its reference, the old tests and the product gap)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_blocks2 import (
    check_mamba23, check_mamba2_step, check_dropout_backward, check_recurrent_options, check_moe, check_ring_keys,
    check_reference, check_window, check_backward, check_autoarima,
)


def test_mamba23() raises:
    check_mamba23()


def test_mamba2_step() raises:
    check_mamba2_step()


def test_dropout_backward() raises:
    check_dropout_backward()


def test_recurrent_options() raises:
    check_recurrent_options()


def test_moe() raises:
    check_moe()


def test_ring_keys() raises:
    check_ring_keys()


def test_reference() raises:
    check_reference()


def test_window() raises:
    check_window()


def test_backward() raises:
    check_backward()


def test_autoarima() raises:
    check_autoarima()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
