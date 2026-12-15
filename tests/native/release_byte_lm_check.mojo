# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu release
"""The 128-step byte language model trained through the C functions, its continuation from the step-64 checkpoint and
every digest against the CPU column's recorded reference, at the release tier only: the standalone wrapper of
tests/native/release_byte_lm.mojo (its module note names what is asserted)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check: tools/ops/native_testsuite.sh `is_linked`
from native.release_byte_lm import check_byte_lm


def test_byte_lm_128_steps() raises:
    check_byte_lm()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
