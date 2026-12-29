# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device rounds' overfitting detector (gbdt/overfitting_detector/od_device.mojo) stops where CatBoost's did, under
Wilcoxon and IncToDec, on three printed curves (overfitting_detector_curves_suite.mojo): the rounds are queued whole
and the register block is read once a curve, as the boosting loop reads it once a chunk."""
from std.memory import bitcast
from std.testing import TestSuite
from max.gpu.host import DeviceContext
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.overfitting_detector_curves_suite import (
    OD_CASES, OD_CURVES, od_case, od_judge, od_squares, od_stops, od_tied_curve, od_tied_detector,
)
from core.bounded_loop_device import LoopRegisters
from core.step_gate import STEP_DONE, STEP_STOP_ITER
from core.transfer import transfer_upload_list
from gbdt.overfitting_detector.od_device import OdDeviceState, od_op_init, od_op_step
from gbdt.overfitting_detector.overfitting_detector import OD_WILCOXON, OverfittingDetector


def _stop(ctx: DeviceContext, detector: OverfittingDetector, curve: List[Float64]) raises -> Int:
    var rounds = len(curve)
    var bits = List[UInt64](capacity=rounds)
    for i in range(rounds):  # small-loop(40 rounds)
        bits.append(bitcast[DType.uint64](curve[i]))
    var losses = transfer_upload_list[DType.uint64](ctx, bits, rounds, rounds)
    var registers = LoopRegisters(ctx)
    registers.reset(ctx)
    var state = OdDeviceState(ctx, rounds if detector.rule == OD_WILCOXON else 0)
    od_op_init(ctx, state, detector)
    for it in range(1, rounds + 1):  # driver-loop: over the rounds
        od_op_step(ctx, registers.words, state, losses, it)
    registers.read(ctx)
    _ = len(losses)  # past the drain
    _ = len(state.words)
    _ = len(state.ring)
    _ = len(state.mult)
    return registers.word(STEP_STOP_ITER) if registers.word(STEP_DONE) != 0 else rounds


def test_device_detector_stops_as_catboost() raises:
    var ctx = DeviceContext()

    def one(unit: Int) raises {imm ctx}:
        var which = unit // OD_CASES
        var at = unit % OD_CASES
        od_judge(_stop(ctx, od_case(at), od_squares(which)), od_stops(which)[at], which, at)

    check_cases_serial("overfitting_detector_curves_device", OD_CURVES * OD_CASES, one)


def test_device_ties() raises:
    var ctx = DeviceContext()
    require(_stop(ctx, od_tied_detector(), od_tied_curve()) == 4, "three equal steps: the ties' variance term")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
