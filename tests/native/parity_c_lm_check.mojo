# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""CausalLM generation (counts, EOS and padding, a failed read, positions, the checkpoint's sampling policy) and the
tokenizers (fingerprint, device boundary) at the core's boundary (lane checks-c): the standalone wrapper of
checks/native_tests/parity_c_lm_suite.mojo (its module note names each check, its reference, the old tests and the
product gaps)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_lm import (
    check_counts, check_eos, check_failed_read, check_positions, check_checkpoint_policy, check_fingerprint,
    check_tokenizer_devices, check_bpe_devices,
)


def test_counts() raises:
    check_counts()


def test_eos() raises:
    check_eos()


def test_failed_read() raises:
    check_failed_read()


def test_positions() raises:
    check_positions()


def test_checkpoint_policy() raises:
    check_checkpoint_policy()


def test_fingerprint() raises:
    check_fingerprint()


def test_tokenizer_devices() raises:
    check_tokenizer_devices()


def test_bpe_devices() raises:
    check_bpe_devices()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
