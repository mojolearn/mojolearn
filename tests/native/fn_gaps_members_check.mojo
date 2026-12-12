# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The spherical transforms', Pelt's and WaveletPacket's member rows (lane fn-gaps): the standalone wrapper of
checks/native_tests/fn_gaps_members_suite.mojo (its module note lists each row and the old tests)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.fn_gaps_members import (
    check_sht_defaults_and_shapes, check_sht_refusals, check_pelt, check_wavelet_packet,
)


def test_sht_defaults_and_shapes() raises:
    check_sht_defaults_and_shapes()


def test_sht_refusals() raises:
    check_sht_refusals()


def test_pelt() raises:
    check_pelt()


def test_wavelet_packet() raises:
    check_wavelet_packet()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
