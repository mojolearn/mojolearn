# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The multi-GPU classical drivers' own arithmetic (lane P1a, 2026-12-07; core/parallel_classical_plan.mojo), checked
against the Python drivers' rules, every expectation worked by hand from them:

  devices   bindings/parallel_plan_door.mojo `plan_indices` + core/parallel_plan_run.mojo `plan_indices_admit`:
            (0, 1, 3) admitted in order; a repeated index, a negative one, a fraction and no index refused in the
            pool's words "ValueError: devices must be distinct nonnegative integer indices"
  (lane p1b2: the row-block plan moved to core/parallel_drive.mojo `par_shards`, checked by parallel_drive_check)

The members the drivers run are checked by their own families' checks; the drivers' device split is RUN OWED on a
two-GPU pod (p1a-RESULT.md). No device is opened here: the same words on both columns."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from parallel.parallel_classical_plan import pc_devices_admit

comptime _DEVICES_TEXT = "ValueError: devices must be distinct nonnegative integer indices"


def _refused(words: List[Float64]) -> String:
    try:
        _ = pc_devices_admit(words)
    except error:
        return String(error)
    return String("")


def test_devices_admitted_in_order() raises:
    var words: List[Float64] = [0.0, 1.0, 3.0]
    var found = pc_devices_admit(words)
    require(len(found) == 3 and found[0] == 0 and found[1] == 1 and found[2] == 3,
            "devices (0, 1, 3) must be admitted as given, in order")


def test_devices_refused_in_the_pool_words() raises:
    var repeated: List[Float64] = [0.0, 1.0, 0.0]
    var negative: List[Float64] = [-1.0]
    var fraction: List[Float64] = [0.0, 1.5]
    var none = List[Float64]()
    require(_refused(repeated) == _DEVICES_TEXT, "a repeated index: " + _refused(repeated))
    require(_refused(negative) == _DEVICES_TEXT, "a negative index: " + _refused(negative))
    require(_refused(fraction) == _DEVICES_TEXT, "a fraction: " + _refused(fraction))
    require(_refused(none) == _DEVICES_TEXT, "no index: " + _refused(none))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
