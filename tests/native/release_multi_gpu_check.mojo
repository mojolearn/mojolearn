# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu release
"""Composed models trained on several devices and by several processes give the bits of one device and one process,
through the library's C function, at the release tier only (one two-GPU machine; a machine with fewer GPUs says NOT
ASSERTED for the two-GPU part): the standalone wrapper of tests/native/release_multi_gpu.mojo (its module note names the
parts and how its child processes are started)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check: tools/ops/native_testsuite.sh `is_linked`
from native.release_multi_gpu import check_multi_gpu, mgpu_child


def test_multi_gpu() raises:
    check_multi_gpu()


def main() raises:
    # a part started by the check itself (release_multi_gpu.mojo THE CHILD PROCESS): one C call, no tests
    if mgpu_child():
        return
    TestSuite.discover_tests[__functions_in_module()]().run()
