# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Sequential's containers, attention, blocks, MoE and recurrent stacks at the core's boundary (lane checks-c): the
standalone wrapper of checks/native_tests/parity_c_blocks_suite.mojo (its module note names each check, its reference
and the old tests)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_blocks import (
    check_one_d_and_containers, check_batch_norm_lengths, check_selective_scan, check_attention_describe,
    check_attention_refusals, check_attention_state, check_block_kinds, check_moe, check_recurrent,
)


def test_one_d_and_containers() raises:
    check_one_d_and_containers()


def test_batch_norm_lengths() raises:
    check_batch_norm_lengths()


def test_selective_scan() raises:
    check_selective_scan()


def test_attention_describe() raises:
    check_attention_describe()


def test_attention_refusals() raises:
    check_attention_refusals()


def test_attention_state() raises:
    check_attention_state()


def test_block_kinds() raises:
    check_block_kinds()


def test_moe() raises:
    check_moe()


def test_recurrent() raises:
    check_recurrent()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
