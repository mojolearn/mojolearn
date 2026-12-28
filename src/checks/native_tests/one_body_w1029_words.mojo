# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The shared leaves of lane w1029 by values worked by hand (audit w1029a, 2026-12-28): what two or more families read
since the merges of one body per operation.

    softplus32 (core/softplus32.mojo): ln(1 + e^x) at 0, 1, -1 and at +-90, where float32 e^-90 is below the smallest
        normal number and the answer is the argument itself (scikit-learn's float64 log(expit(-90)) is -90, finite)
    SGDClassifier.predict_log_proba's two columns of a row with decision d are [-softplus(d), -softplus(-d)]
        (scikit-learn 1.9.1: np.log of predict_proba, whose binary row is [1 - expit(d), expit(d)]): at d = 1 they are
        the logarithms of 0.26894142 and 0.73105858, which sum to one
    heap_sort_ascending (core/heap_words.mojo): float32 and uint64 words, ties and the lengths 0 and 1
    the L-BFGS decisions (core/lbfgs_words.mojo): the Armijo test, the gradient test and the four verdicts
"""
from std.math import exp, nan
from std.testing import TestSuite

from checks.native_tests.testsuite_cases import require
from core.heap_words import heap_sort_ascending
from core.lbfgs_words import (
    LS_INVALID_DIR, LS_MAX_ITERS_REACHED, LS_SUCCESS, OPT_LS_FAILED, OPT_MAX_ITERS_REACHED, OPT_NUMERIC_ERROR,
    OPT_SUCCESS, lbfgs_armijo_ok, lbfgs_change_small, lbfgs_gradient_small, lbfgs_stop, lbfgs_value_ok,
)
from core.softplus32 import softplus32


def _near(got: Float32, want: Float64, tol: Float64) -> Bool:
    return abs(Float64(got) - want) <= tol


def test_softplus_by_hand() raises:
    # ln 2 = 0.693147180559945; ln(1 + e) = 1.313261687518223; ln(1 + 1/e) = 0.313261687518223
    require(_near(softplus32(Float32(0.0)), 0.693147180559945, 2.0e-7), "softplus32(0) is not ln 2")
    require(_near(softplus32(Float32(1.0)), 1.313261687518223, 4.0e-7), "softplus32(1) is not ln(1 + e)")
    require(_near(softplus32(Float32(-1.0)), 0.313261687518223, 2.0e-7), "softplus32(-1) is not ln(1 + 1/e)")
    # e^-90 = 8.2e-40 is below float32's smallest normal number (1.18e-38): the tail is flushed, exactly
    require(softplus32(Float32(-90.0)) == Float32(0.0), "softplus32(-90) is not 0")
    require(softplus32(Float32(90.0)) == Float32(90.0), "softplus32(90) is not 90")


def test_log_probabilities_of_one_row_by_hand() raises:
    # decision d = 1: predict_proba is [1 - expit(1), expit(1)] = [0.26894142, 0.73105858]
    var d = Float32(1.0)
    var log_p0 = -softplus32(d)
    var log_p1 = -softplus32(-d)
    require(_near(log_p0, -1.313261687518223, 4.0e-7), "log(1 - expit(1))")
    require(_near(log_p1, -0.313261687518223, 2.0e-7), "log(expit(1))")
    require(abs(exp(Float64(log_p0)) + exp(Float64(log_p1)) - 1.0) <= 1.0e-6, "the two probabilities do not sum to one")
    # the logit: log p1 - log p0 = d
    require(_near(log_p1 - log_p0, 1.0, 1.0e-6), "the logit of the row is not its decision")
    # a decision of -90: float32 expit underflows; the logarithm is the decision, finite
    require(-softplus32(Float32(90.0)) == Float32(-90.0), "log(expit(-90)) is not -90")


def test_heap_sort_float32_by_hand() raises:
    var v: List[Float32] = [3.0, -1.0, 2.0, 2.0, 0.5]
    heap_sort_ascending[DType.float32](v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 5)
    require(v[0] == Float32(-1.0) and v[1] == Float32(0.5) and v[2] == Float32(2.0) and v[3] == Float32(2.0)
            and v[4] == Float32(3.0), "five float32 words are not ascending")
    var one: List[Float32] = [7.0]
    heap_sort_ascending[DType.float32](one.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1)
    heap_sort_ascending[DType.float32](one.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 0)
    require(one[0] == Float32(7.0), "a list of one word moved")
    var two: List[Float32] = [2.0, 1.0]
    heap_sort_ascending[DType.float32](two.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 2)
    require(two[0] == Float32(1.0) and two[1] == Float32(2.0), "two words are not ascending")
    _ = len(v)
    _ = len(one)
    _ = len(two)


def test_heap_sort_uint64_by_hand() raises:
    var u: List[UInt64] = [5, 1, 4, 1, 0, 9]
    # the last four words alone, from an offset pointer (the scorecard's form): [4, 1, 0, 9] -> [0, 1, 4, 9]
    heap_sort_ascending[DType.uint64](u.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(2), 4)
    require(u[0] == UInt64(5) and u[1] == UInt64(1), "the words before the offset moved")
    require(u[2] == UInt64(0) and u[3] == UInt64(1) and u[4] == UInt64(4) and u[5] == UInt64(9),
            "four uint64 words from an offset are not ascending")
    heap_sort_ascending[DType.uint64](u.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 6)
    require(u[0] == UInt64(0) and u[1] == UInt64(1) and u[2] == UInt64(1) and u[3] == UInt64(4) and u[4] == UInt64(5)
            and u[5] == UInt64(9), "six uint64 words are not ascending")
    _ = len(u)


def test_lbfgs_tests_by_hand() raises:
    # Armijo: accepted when fx > fx_init + step * dg_test is false. 1 + 1 * (-0.5) = 0.5
    require(not lbfgs_armijo_ok(Float32(1.0), Float32(1.0), Float32(1.0), Float32(-0.5)), "1.0 > 0.5 was accepted")
    require(lbfgs_armijo_ok(Float32(0.4), Float32(1.0), Float32(1.0), Float32(-0.5)), "0.4 > 0.5 was refused")
    require(lbfgs_armijo_ok(nan[DType.float32](), Float32(1.0), Float32(1.0), Float32(-0.5)),
            "a NaN objective is accepted here (the verdict stops on it)")
    # the gradient test: gnorm <= epsilon * max(fx, epsilon); 1e-3 * 2 = 2e-3
    require(lbfgs_gradient_small(Float32(2.0), Float32(1.0e-3), Float32(1.0e-3)), "1e-3 <= 2e-3")
    require(not lbfgs_gradient_small(Float32(2.0), Float32(3.0e-3), Float32(1.0e-3)), "3e-3 <= 2e-3")
    # the change test: |before - fx| <= delta * max(fx, epsilon); 1e-6 * 2 = 2e-6
    require(lbfgs_change_small(Float32(2.000001), Float32(2.0), Float32(1.0e-3), Float32(1.0e-6)), "about 1e-6 <= 2e-6")
    require(not lbfgs_change_small(Float32(2.1), Float32(2.0), Float32(1.0e-3), Float32(1.0e-6)), "0.1 <= 2e-6")
    require(lbfgs_value_ok(Float32(1.0)) and not lbfgs_value_ok(nan[DType.float32]()), "a number, and a NaN")


def test_lbfgs_verdicts_by_hand() raises:
    var ftol = Float32(1.0e-4)
    # a step taken, not converged: goes on, nothing restored, the code untouched
    var code = OPT_MAX_ITERS_REACHED
    var restore = True
    require(not lbfgs_stop(True, LS_SUCCESS, Float32(0.9), Float32(1.0), ftol, False, code, restore), "went on")
    require(code == OPT_MAX_ITERS_REACHED and not restore, "a step taken leaves the code and restores nothing")
    # converged
    code = OPT_MAX_ITERS_REACHED
    require(lbfgs_stop(True, LS_SUCCESS, Float32(0.9), Float32(1.0), ftol, True, code, restore), "converged stops")
    require(code == OPT_SUCCESS and not restore, "converged is OPT_SUCCESS")
    # a NaN objective after a line search that returned success: a numeric error, the iterate restored
    code = OPT_MAX_ITERS_REACHED
    require(lbfgs_stop(False, LS_SUCCESS, nan[DType.float32](), Float32(1.0), ftol, False, code, restore), "NaN stops")
    require(code == OPT_NUMERIC_ERROR and restore, "a NaN objective is OPT_NUMERIC_ERROR and restores")
    # a failed line search (an ascent direction): failed, restored
    code = OPT_MAX_ITERS_REACHED
    require(lbfgs_stop(True, LS_INVALID_DIR, Float32(1.0), Float32(1.0), ftol, False, code, restore), "failed stops")
    require(code == OPT_LS_FAILED and restore, "a failed line search is OPT_LS_FAILED and restores")
    # in doubt: the search ran out, the objective did not grow past fxp + ftol and did not improve by ftol either:
    # accepted (not restored), then stopped as failed
    code = OPT_MAX_ITERS_REACHED
    require(lbfgs_stop(True, LS_MAX_ITERS_REACHED, Float32(1.0), Float32(1.0), ftol, False, code, restore),
            "in doubt without progress stops")
    require(code == OPT_LS_FAILED and not restore, "in doubt keeps the iterate and is OPT_LS_FAILED")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
