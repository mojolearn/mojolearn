# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Sequential's layer methods at the core's boundary (lane checks-c): the standalone wrapper of
checks/native_tests/parity_c_layers_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_layers import (
    check_activation_describe, check_activation_defaults, check_activation_refusals, check_prelu_fit,
    check_extra_names_describe, check_extra_defaults, check_extra_refusals, check_glu_halves, check_extra_round_trip,
    check_conv_describe, check_conv_refusals_add, check_conv_refusals_fit, check_conv_round_trip, check_norms,
    check_log_softmax, check_coverage,
)


def test_activation_describe() raises:
    check_activation_describe()


def test_activation_defaults() raises:
    check_activation_defaults()


def test_activation_refusals() raises:
    check_activation_refusals()


def test_prelu_fit() raises:
    check_prelu_fit()


def test_extra_names_describe() raises:
    check_extra_names_describe()


def test_extra_defaults() raises:
    check_extra_defaults()


def test_extra_refusals() raises:
    check_extra_refusals()


def test_glu_halves() raises:
    check_glu_halves()


def test_extra_round_trip() raises:
    check_extra_round_trip()


def test_conv_describe() raises:
    check_conv_describe()


def test_conv_refusals_add() raises:
    check_conv_refusals_add()


def test_conv_refusals_fit() raises:
    check_conv_refusals_fit()


def test_conv_round_trip() raises:
    check_conv_round_trip()


def test_norms() raises:
    check_norms()


def test_log_softmax() raises:
    check_log_softmax()


def test_coverage() raises:
    check_coverage()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
