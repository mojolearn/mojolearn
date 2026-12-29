# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host overfitting detector stops where CatBoost's did, under Wilcoxon and IncToDec, on three printed curves
(overfitting_detector_curves_suite.mojo)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.overfitting_detector_curves_suite import (
    OD_CASES, OD_CURVES, od_case, od_judge, od_squares, od_stops, od_tied_curve, od_tied_detector,
)
from gbdt.overfitting_detector.overfitting_detector import OverfittingDetector


def _stop(var detector: OverfittingDetector, curve: List[Float64]) -> Int:
    for i in range(len(curve)):  # small-loop(40 rounds)
        detector.add_error(curve[i])
        if detector.is_need_stop():
            return i + 1
    return len(curve)


def _one(unit: Int) raises:
    var which = unit // OD_CASES
    var at = unit % OD_CASES
    od_judge(_stop(od_case(at), od_squares(which)), od_stops(which)[at], which, at)


def test_detector_stops_as_catboost() raises:
    check_cases("overfitting_detector_curves", OD_CURVES * OD_CASES, _one)


def test_ties() raises:
    require(_stop(od_tied_detector(), od_tied_curve()) == 4, "three equal steps: the ties' variance term")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
