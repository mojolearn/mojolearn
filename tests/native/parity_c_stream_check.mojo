# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Streamed fits from a BatchSource (Sequential.fit(source=) and the recurrent estimators) at the core's boundary
(lane checks-c): the standalone wrapper of checks/native_tests/parity_c_stream_suite.mojo (its module note names
each check, its reference and the old tests)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_stream import (
    check_sequential_fields, check_sequential_refusals, check_sequential_resume, check_sequential_validation,
    check_recurrent_fit, check_recurrent_weights, check_recurrent_validation, check_recurrent_source_equals_arrays,
)


def test_sequential_fields() raises:
    check_sequential_fields()


def test_sequential_refusals() raises:
    check_sequential_refusals()


def test_sequential_resume() raises:
    check_sequential_resume()


def test_sequential_validation() raises:
    check_sequential_validation()


def test_recurrent_fit() raises:
    check_recurrent_fit()


def test_recurrent_weights() raises:
    check_recurrent_weights()


def test_recurrent_validation() raises:
    check_recurrent_validation()


def test_recurrent_source_equals_arrays() raises:
    check_recurrent_source_equals_arrays()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
