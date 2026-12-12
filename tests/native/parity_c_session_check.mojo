# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""ops.Session operations at the core's boundary (lane checks-c): the standalone wrapper of
checks/native_tests/parity_c_session_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_session import (
    check_conv, check_pool, check_resize_pad, check_extra, check_rest, check_flip_scatter,
)


def test_conv() raises:
    check_conv()


def test_pool() raises:
    check_pool()


def test_resize_pad() raises:
    check_resize_pad()


def test_extra() raises:
    check_extra()


def test_rest() raises:
    check_rest()


def test_flip_scatter() raises:
    check_flip_scatter()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
