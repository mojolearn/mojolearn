# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The multi-GPU classical drivers' own arithmetic (lane P1a, 2026-12-07; core/parallel_classical_plan.mojo), checked
against the Python drivers' rules, every expectation worked by hand from them:

  devices   bindings/parallel_plan_door.mojo `plan_indices` + core/parallel_plan_run.mojo `plan_indices_admit`:
            (0, 1, 3) admitted in order; a repeated index, a negative one, a fraction and no index refused in the
            pool's words "ValueError: devices must be distinct nonnegative integer indices"
  blocks    bindings/parallel_shard_common_door.mojo `shard_ranges` / core/parallel_shard_common_run.mojo
            `shard_bounds` (range(0, rows, width), min(start + width, rows) ends) and the pool's placement r mod k:
            8 rows, width 3, 2 devices -> (0, 3, 0), (3, 6, 1), (6, 8, 0); 4 rows, width 4, 1 device -> (0, 4, 0);
            0 rows -> no block; width 0 refused "ValueError: rows_per_shard must be a positive int"

The members the drivers run are checked by their own families' checks; the drivers' device split is RUN OWED on a
two-GPU pod (p1a-RESULT.md). No device is opened here: the same words on both columns."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.parallel_classical_plan import pc_devices_admit, pc_rbf_block_plan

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


def test_rbf_blocks_follow_shard_bounds() raises:
    var plan = pc_rbf_block_plan(8, 3, 2)
    var want: List[Int] = [0, 3, 0, 3, 6, 1, 6, 8, 0]
    require(len(plan) == len(want), "8 rows by 3 on 2 devices: " + String(len(plan) // 3) + " blocks, expected 3")
    for i in range(len(want)):  # small-loop(nine words)
        require(plan[i] == want[i], "8 rows by 3 on 2 devices: word " + String(i) + " is " + String(plan[i])
                + ", expected " + String(want[i]))
    var one = pc_rbf_block_plan(4, 4, 1)
    require(len(one) == 3 and one[0] == 0 and one[1] == 4 and one[2] == 0, "4 rows by 4 on 1 device: one block (0, 4, 0)")
    require(len(pc_rbf_block_plan(0, 3, 2)) == 0, "no rows: no block")


def test_rbf_width_refused() raises:
    var text = String("")
    try:
        _ = pc_rbf_block_plan(8, 0, 1)
    except error:
        text = String(error)
    require(text == "ValueError: rows_per_shard must be a positive int", "width 0: " + text)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
