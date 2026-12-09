# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""TSNE through PCA, the tokenizer's vocabulary refusals and the LayerNorm module at the core's boundary (lane
checks-c): the standalone wrapper of checks/native_tests/parity_c_misc_suite.mojo (its module note names each check,
its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_c_misc_suite import check_tsne, check_bpe_refusals, check_layer_norm


def test_tsne() raises:
    check_tsne()


def test_bpe_refusals() raises:
    check_bpe_refusals()


def test_layer_norm() raises:
    check_layer_norm()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
