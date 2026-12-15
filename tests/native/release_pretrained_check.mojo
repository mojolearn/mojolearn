# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu release
"""The six pretrained networks of the paper's Appendix C.4 imported and run through the C functions, their output
digests against the CPU column's recorded reference, at the release tier only: the standalone wrapper of
tests/native/release_pretrained.mojo (its module note names what is asserted and where the model files come from)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check: tools/ops/native_testsuite.sh `is_linked`
from native.release_pretrained import check_pretrained


def test_six_pretrained_networks() raises:
    check_pretrained()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
