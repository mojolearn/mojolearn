# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.SGD.step_all_reduce
"""THE OPTIMIZER'S GRADIENT ALL-REDUCE (lane dist-optim, 2026-12-07): training/optimizer_all_reduce.mojo
`all_reduce_run` on the host column, with expectations derived by hand (exact float32 values):

  0  FOLD, W = R = 4, two tensors of one element: replicas [1 | 2], [3 | -2], [0.5 | 4], [-0.5 | 0]:
     quotients 0.25 + 0.75 + 0.125 - 0.125 = 1.0 and 0.5 - 0.5 + 1 + 0 = 1.0
  1  SCALE, the same replicas: dst (replica-major) = [0.25, 0.5, 0.75, -0.5, 0.125, 1.0, -0.125, 0.0]
  2  ORDER, W = R = 4, one element: 2^24, 1, -2^24, 1: quotients 2^22, 0.25, -2^22, 0.25; ascending rank:
     2^22 + 0.25 rounds to 2^22 (float32 spacing 0.5 there: a tie, to the even word), - 2^22 = 0, + 0.25 = 0.25
     (rank order 0, 2, 1, 3 would give 0.5): the fold's order is the replicas' rank order
  3  REFUSALS: world_size 2 with 3 replicas ("world_size 2 is smaller than the 3 replica gradients given")

FAIL-PROOF EDIT (a registered fault arm, tools/identity_lanes/native_faults.checks): the host fold skips the last
replica (training/sabotage/dist_optim_skip_last_replica.patch): case 0 reads 1.125 and case 2 reads 0.0.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require, CPU_COLUMN_BUILD
from core.device_plan import DevicePlan
from training.optimizer_all_reduce import AllReduceDevices, all_reduce_run, ALL_REDUCE_FOLD, ALL_REDUCE_SCALE

comptime CHECK_CASES = 4


def _plan() -> DevicePlan:
    var devices: List[Int] = [0]
    return DevicePlan(String("1"), 1, 0, devices^, False)


def _run(replicas: List[List[Float32]], sizes: List[Int], world: Int, form: Int) raises -> List[Float32]:
    """replicas[r] holds the replica's tensors back to back (sizes[j] each)."""
    var offsets: List[Int] = [0]
    for j in range(len(sizes)):  # driver-loop: over the tensors
        offsets.append(offsets[j] + sizes[j])
    var n = offsets[len(sizes)]
    var parts = List[Int]()
    for r in range(len(replicas)):  # driver-loop: over the replicas
        for j in range(len(sizes)):  # driver-loop: over the tensors
            parts.append(Int(replicas[r].unsafe_ptr()) + offsets[j] * 4)
    var out = List[Float32](length=(n if form == ALL_REDUCE_FOLD else n * len(replicas)), fill=Float32(-7))
    var s = AllReduceDevices()
    all_reduce_run(s, _plan(), Int(out.unsafe_ptr()), parts, offsets, len(replicas), world, form)
    _ = len(replicas)
    return out^


def _same(got: List[Float32], want: List[Float32], what: String) raises:
    require(len(got) == len(want), what + ": length " + String(len(got)) + ", want " + String(len(want)))
    for i in range(len(want)):  # driver-loop: over the expected words
        require(got[i] == want[i], what + "[" + String(i) + "] = " + String(got[i]) + ", want " + String(want[i]))


def _four() -> List[List[Float32]]:
    var r: List[List[Float32]] = [[Float32(1), Float32(2)], [Float32(3), Float32(-2)], [Float32(0.5), Float32(4)],
                                  [Float32(-0.5), Float32(0)]]
    return r^


def run_case(which: Int) raises:
    var sizes: List[Int] = [1, 1]
    if which == 0:
        _same(_run(_four(), sizes, 4, ALL_REDUCE_FOLD), [Float32(1), Float32(1)], "fold")
    elif which == 1:
        _same(_run(_four(), sizes, 4, ALL_REDUCE_SCALE),
              [Float32(0.25), Float32(0.5), Float32(0.75), Float32(-0.5), Float32(0.125), Float32(1), Float32(-0.125),
               Float32(0)], "scale")
    elif which == 2:
        var big = Float32(16777216)
        var r: List[List[Float32]] = [[big], [Float32(1)], [-big], [Float32(1)]]
        var one: List[Int] = [1]
        _same(_run(r, one, 4, ALL_REDUCE_FOLD), [Float32(0.25)], "order")
    else:
        var r: List[List[Float32]] = [[Float32(1)], [Float32(2)], [Float32(3)]]
        var one: List[Int] = [1]
        var refused = String("")
        try:
            _ = _run(r, one, 2, ALL_REDUCE_FOLD)
        except error:
            refused = String(error)
        require(refused == "ValueError: all-reduce: world_size 2 is smaller than the 3 replica gradients given",
                 "refusal: " + refused)


def test_optimizer_all_reduce() raises:
    comptime if CPU_COLUMN_BUILD:
        def task(unit: Int) raises:
            run_case(unit)

        check_cases("optimizer_all_reduce_check", CHECK_CASES, task)


def main() raises:
    var suite = TestSuite()
    suite.test[test_optimizer_all_reduce]()
    suite^.run()
