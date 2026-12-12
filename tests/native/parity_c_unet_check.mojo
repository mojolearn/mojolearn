# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""UNet, segmentation losses and float16 prediction at the core's boundary (lane checks-c): the standalone wrapper of
checks/native_tests/parity_c_unet_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_unet import check_unet_layers, check_unet_fits, check_float16


def test_unet_layers() raises:
    check_unet_layers()


def test_unet_fits() raises:
    check_unet_fits()


def test_float16() raises:
    check_float16()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
