# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An MLP resume refuses corrupt optimizer checkpoint counters (audit parity-tests E, chunk 1, 2026-12-09; from
e8b04101e1^ bindings/mojolearn/tests/test_mlp_partial_fit_boundary.py
`test_resume_refuses_checkpoint_conversion_hooks_and_corrupt_counters`, its counter arms: epochs 0, a sample count
of int64 max and a negative no-improvement count are refused with "checkpoint counters"). The old test edited the
Python-held checkpoint tuple; the checkpoint is the core's `MLPProgress` now (sequence/mlp_progress.mojo), and
`check_resume` is the one check a resume makes. The overflowing sample count is
checks/native_tests/xseq_neural_run.mojo `test_saved_mlp_counters_leave_room_for_the_next_schedule_step`; here the
other two arms and the admitted control.

  0  the control: epochs 2, samples 6, no improvement 1, reported 2 / 6, two losses: admitted
  1  epochs 0 (reported 0, no losses): refused
  2  no improvement -1: refused
  3  no improvement above the epoch count: refused

Each case is an independent unit across the host cores (`check_cases`).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from sequence.mlp_progress import MLPProgress

comptime PARITY_MLP_CASES = 4
comptime _REFUSAL = "ValueError: invalid MLP optimizer checkpoint counters"


def counter_case(unit: Int) raises:
    if unit == 0:
        MLPProgress(2, 6, 1, 4, 4, 0.125, 0.5, 0.75, 1.0).check_resume(4, 2, 6, 2)
        return
    var progress = MLPProgress(2, 6, 1, 4, 4, 0.125, 0.5, 0.75, 1.0)
    var epochs = 2
    var losses = 2
    if unit == 1:
        progress.epochs = Int64(0)
        epochs = 0
        losses = 0
    elif unit == 2:
        progress.no_improvement = Int64(-1)
    else:
        progress.no_improvement = Int64(3)
    try:
        progress.check_resume(4, epochs, 6, losses)
        raise Error("counter arm " + String(unit) + " was admitted")
    except problem:
        require(String(problem) == _REFUSAL, "counter arm " + String(unit) + ": unexpected refusal: " + String(problem))


def test_mlp_checkpoint_counters() raises:
    check_cases("parity_mlp counters", PARITY_MLP_CASES, counter_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
