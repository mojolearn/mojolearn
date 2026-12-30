# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The refusals of the neural regressors' `score` (`sequence/xseq_score_run.mojo`;
lane doorsplit-cnn-xseq, 2026-11-11): one case per check, the texts on literal
shapes and float32 words.

The cases are independent units and run across the native host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from sequence.xseq_score_run import xseq_run_vector_finite, xseq_run_weights_check

comptime XSEQ_SCORE_RUN_CASES = 2


def _refuses(problem: Error, text: String) raises:
    require(String(problem) == text, "refusal text: got '" + String(problem) + "', expected '" + text + "'")


def _weights_refusal(shape: List[Int], n: Int, values: List[Float32], text: String) raises:
    try:
        xseq_run_weights_check(shape, n, Int(values.unsafe_ptr()))
        require(False, "weights accepted: " + text)
    except problem:
        _refuses(problem, text)
    _ = values


def run_case(unit: Int) raises:
    if unit == 0:
        var values: List[Float32] = [1.0, 2.0, 3.0]
        xseq_run_vector_finite(Int(values.unsafe_ptr()), 3, "y_true")
        values[1] = Float32(1.0) / Float32(0.0)
        try:
            xseq_run_vector_finite(Int(values.unsafe_ptr()), 3, "y_true")
            require(False, "infinite target accepted")
        except problem:
            _refuses(problem, "ValueError: mojolearn metrics: y_true contains NaN or infinity; remove or "
                     + "replace the non-finite values first")
        _ = values
    else:
        var good: List[Float32] = [0.0, 1.0, 2.0]
        xseq_run_weights_check([3], 3, Int(good.unsafe_ptr()))
        _ = good
        _weights_refusal([3, 1], 3, [1.0, 1.0, 1.0],
                         "ValueError: mojolearn r2_score: sample_weight must be 1-D, got shape (3, 1)")
        _weights_refusal([2], 3, [1.0, 1.0],
                         "ValueError: mojolearn r2_score: sample_weight has 2 entries for 3 samples")
        _weights_refusal([2], 2, [1.0, Float32(1.0) / Float32(0.0)],
                         "ValueError: mojolearn r2_score: sample_weight must have finite nonnegative entries")
        _weights_refusal([2], 2, [1.0, -1.0],
                         "ValueError: mojolearn r2_score: sample_weight must have finite nonnegative entries")
        _weights_refusal([2], 2, [0.0, 0.0],
                         "ValueError: mojolearn r2_score: sample_weight must have positive total weight")


def test_cases() raises:
    check_cases("run_case", XSEQ_SCORE_RUN_CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
