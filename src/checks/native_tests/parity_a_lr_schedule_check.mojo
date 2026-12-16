# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Parity of the old learning-rate schedule test (audit parity-tests E, chunk 4, 2026-12-09), host column: what
bindings/mojolearn/tests/test_lr_schedule_block.py (last at e8b04101e1^) checked of the core and no current native
check did. checks/native_tests/lr_schedule_check.mojo holds the closed forms on 40-step windows; this file holds the
old test's relations on the old test's six schedules over 601 steps, across the 256-step blocks of the schedule
table (sequence/lr_table.mojo LR_BLOCK):

  test_block_matches_series_in_every_order: `lr_at(t)` (one step, lr_spec_value) is the word `lr_values(601)`
    (one fill from step 1, lr_spec_fill) holds at index t - 1, for every step of each schedule, in any order (every
    step is its own case across the host cores, so no order is privileged); a three-step fill that starts at a block
    edge (255 .. 258, 511 .. 514) is the series' words there; `bits_at(257)` is the word of index 256.
  test_refusals_unchanged: OneCycleLR(0.1, 10): step 0 is refused ONE-BASED, step 12 is beyond total_steps 10 + 1,
    in the words optimizer_schedule_refusal gives the adapters; step 11 is answered and is the series' last word.

The schedules (the old test's `_schedules()`, as sequence/lr_table.mojo LrSpec reads them):
  0 ConstantLR(1e-3, warmup_steps=300)                               kind 0,  a 300, b -1
  1 WarmupLinearLR(1e-3, warmup 100, total 700, min_lr 1e-5)         kind 1,  a 100, b 700
  2 WarmupCosineLR(3e-4, warmup 50, total 900, min_lr 3e-5)          kind 2,  a 50,  b 900
  3 StepLR(0.1, 70, 0.5)                                             kind 20, a 70
  4 ExponentialLR(0.1, 0.999)                                        kind 20, a 1
  5 OneCycleLR(0.1, 600) (cos, two-phase, div 25, final 1e4, pct 0.3) kind 10, c 600
Expected values are the core's own series (an equality of two routes, no reference library).

PARALLEL PLAN: the six series fills are six cases, then every (schedule, step) pair and every (schedule, window) pair
is its own case (check_cases across the host cores).
"""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import check_cases, require
from core.hostptr import f32_ptr
from sequence.lr_table import LrSpec, lr_spec_fill, lr_spec_value, LR_ONE_BASED, LR_BEYOND
from training.optimizer_schedule_plan import optimizer_schedule_refusal

comptime SCHEDULES = 6
# OneCycleLR answers through total_steps + 1 (the old test's n = 601)
comptime SERIES = 601
# the window starts of the old test's block-edge order [1, 256, 257, 512, 513, 255, 258, 1], three steps each
comptime WINDOWS = 9


def _spec(which: Int) -> LrSpec:
    if which == 0:
        return LrSpec(0, 300, -1, 0, 1e-3, 0.0, 0.0, 0.0)
    if which == 1:
        return LrSpec(1, 100, 700, 0, 1e-3, 1e-5, 0.0, 0.0)
    if which == 2:
        return LrSpec(2, 50, 900, 0, 3e-4, 3e-5, 0.0, 0.0)
    if which == 3:
        return LrSpec(20, 70, 0, 0, 0.1, 0.5, 0.0, 0.0)
    if which == 4:
        return LrSpec(20, 1, 0, 0, 0.1, 0.999, 0.0, 0.0)
    return LrSpec(10, 0, 0, 600, 0.1, 25.0, 1e4, 0.3)


def _window_start(which: Int) -> Int:
    var starts: List[Int] = [1, 254, 255, 256, 257, 510, 511, 512, 513]
    return starts[which]


def _series() raises -> List[Float32]:
    """lr_values(601) of every schedule, one fill from step 1 each, schedule s at [s * 601, (s + 1) * 601)."""
    var flat = List[Float32](length=SCHEDULES * SERIES, fill=Float32(-1))
    var base = Int(flat.unsafe_ptr())
    def fill(which: Int) raises {imm base}:
        var got = lr_spec_fill(_spec(which), 1, SERIES, f32_ptr(base + 4 * which * SERIES))
        require(got[0] == 0 and got[1] == SERIES, "schedule " + String(which) + ": lr_values(601) refused, status "
                + String(got[0]) + " at index " + String(got[1]))
    check_cases("lr_values(601)", SCHEDULES, fill)
    return flat^


def test_block_matches_series_in_every_order() raises:
    var flat = _series()
    var sp = flat.unsafe_ptr()
    def one_step(unit: Int) raises {imm sp}:
        var which = unit // SERIES
        var t = unit % SERIES + 1
        var got = lr_spec_value(_spec(which), t)
        require(got.status == 0, "schedule " + String(which) + ": lr_at(" + String(t) + ") refused, status "
                + String(got.status))
        var want = sp[which * SERIES + t - 1]
        require(bitcast[DType.uint32](got.value) == bitcast[DType.uint32](want), "schedule " + String(which)
                + ": lr_at(" + String(t) + ") = " + String(got.value) + ", lr_values holds " + String(want))
    check_cases("lr_at(t) == lr_values(601)[t - 1]", SCHEDULES * SERIES, one_step)

    def window(unit: Int) raises {imm sp}:
        var which = unit // WINDOWS
        var t0 = _window_start(unit % WINDOWS)
        var words = List[Float32](length=5, fill=Float32(31415.5))
        var got = lr_spec_fill(_spec(which), t0, 3, f32_ptr(Int(words.unsafe_ptr()) + 4))
        require(got[0] == 0 and got[1] == 3, "schedule " + String(which) + ": the fill from " + String(t0)
                + " refused")
        for k in range(3):  # small-loop(the window's three words)
            require(bitcast[DType.uint32](words[1 + k]) == bitcast[DType.uint32](sp[which * SERIES + t0 - 1 + k]),
                    "schedule " + String(which) + ": the block-edge fill from " + String(t0) + " differs at step "
                    + String(t0 + k))
        require(words[0] == Float32(31415.5) and words[4] == Float32(31415.5),
                "schedule " + String(which) + ": the fill from " + String(t0) + " wrote outside its three words")
    check_cases("block-edge windows", SCHEDULES * WINDOWS, window)

    def bits_257(which: Int) raises {imm sp}:
        var got = lr_spec_value(_spec(which), 257)
        require(got.status == 0 and bitcast[DType.uint32](got.value) == bitcast[DType.uint32](sp[which * SERIES + 256]),
                "schedule " + String(which) + ": bits_at(257) is not the word of lr_values index 256")
    check_cases("bits_at(257)", SCHEDULES, bits_257)
    _ = len(flat)  # read through `sp` above: named after its last use


def _refusal_case(which: Int) raises:
    var spec = LrSpec(10, 0, 0, 10, 0.1, 25.0, 1e4, 0.3)  # OneCycleLR(0.1, 10)
    var words = List[Float32](length=12, fill=Float32(0))
    var dst = f32_ptr(Int(words.unsafe_ptr()))
    if which == 0:
        var got = lr_spec_fill(spec, 0, 1, dst)
        require(got[0] == LR_ONE_BASED, "lr_at(0) was not refused ONE-BASED: status " + String(got[0]))
        var said = String(optimizer_schedule_refusal(got[0], 0, 2, spec.c))
        require(said == "ValueError: schedule step t is ONE-BASED", "lr_at(0) refused as '" + said + "'")
    elif which == 1:
        var got = lr_spec_fill(spec, 12, 1, dst)
        require(got[0] == LR_BEYOND and got[1] == 0, "lr_at(12) was not refused beyond total_steps: status "
                + String(got[0]))
        var said = String(optimizer_schedule_refusal(got[0], 12 + got[1], 2, spec.c))
        require("is beyond total_steps 10" in said and said.startswith("ValueError: "),
                "lr_at(12) refused as '" + said + "'")
    else:
        var series = lr_spec_fill(spec, 1, 11, dst)
        require(series[0] == 0 and series[1] == 11, "lr_values(11) of OneCycleLR(0.1, 10) refused")
        var last = lr_spec_value(spec, 11)
        require(last.status == 0 and bitcast[DType.uint32](last.value) == bitcast[DType.uint32](words[10]),
                "lr_at(11) is not lr_values(11)[10]")
    _ = len(words)  # written through `dst`: named after the last fill


def test_refusals_unchanged() raises:
    check_cases("OneCycleLR(0.1, 10) refusals", 3, _refusal_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
