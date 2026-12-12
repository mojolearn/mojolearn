# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Sequential's 3-D layers, layer objects, AFNO2D and the 3-D U-Net at the core's boundary (lane checks-c): the
standalone wrapper of checks/native_tests/parity_c_layers3d_suite.mojo (its module note names each check, its
reference and the old tests)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check (lane w22-core): tools/ops/native_testsuite.sh `is_linked`
from native.parity_c_layers3d import (
    check_conv3d_describe, check_conv3d_refusals, check_conv3d_fit, check_3d_norms_flip, check_layer_objects,
    check_layers3d_fit, check_unet3d, check_afno2d, check_sliding_window,
)


def test_conv3d_describe() raises:
    check_conv3d_describe()


def test_conv3d_refusals() raises:
    check_conv3d_refusals()


def test_conv3d_fit() raises:
    check_conv3d_fit()


def test_3d_norms_flip() raises:
    check_3d_norms_flip()


def test_layer_objects() raises:
    check_layer_objects()


def test_layers3d_fit() raises:
    check_layers3d_fit()


def test_unet3d() raises:
    check_unet3d()


def test_afno2d() raises:
    check_afno2d()


def test_sliding_window() raises:
    check_sliding_window()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
