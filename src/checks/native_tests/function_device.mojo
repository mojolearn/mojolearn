# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PUBLIC FUNCTION'S DEVICE (core/function_device.mojo `function_device_member`), in a process with no Python: a
model-selection tool's device is handed to a member that names none; the member's own is kept when the tool says None;
equal words are admitted; different explicit words are refused naming the tool and the member's class.

FAIL-PROOF EDIT (must make the case fail): drop the final raise of `function_device_member`.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.device_route import DEVICE_CPU, DEVICE_GPU, DEVICE_INSTALL
from core.function_device import function_device_member

comptime CASES = 1


def _member_words(request: Int, member: Int) -> String:
    try:
        _ = function_device_member(request, member, "cross_val_score", "Ridge")
    except problem:
        return String(problem)
    return String("")


def run_case(which: Int) raises:
    require(function_device_member(DEVICE_CPU, DEVICE_INSTALL, "t", "M") == DEVICE_CPU, "tool hands its device")
    require(function_device_member(DEVICE_INSTALL, DEVICE_GPU, "t", "M") == DEVICE_GPU, "member keeps its own")
    require(function_device_member(DEVICE_INSTALL, DEVICE_INSTALL, "t", "M") == DEVICE_INSTALL, "both None")
    require(function_device_member(DEVICE_GPU, DEVICE_GPU, "t", "M") == DEVICE_GPU, "equal words admitted")
    var got = _member_words(DEVICE_CPU, DEVICE_GPU)
    require(got == "ValueError: cross_val_score was given device='cpu' but its estimator Ridge was constructed "
        + "with device='gpu'; give both the same device, or leave one of them None", "conflict: " + got)


def test_function_device() raises:
    check_cases("function_device", CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
