# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Two shared bodies no verify lane judges by value (lane w886a, 2026-12-25), against answers worked by hand.

  the float64 softmax line of the `fast` classifiers (core/softmax64_line.mojo: x_prep/proba64.mojo and
  x_neighbors/proba64_nc.mojo call it; no identical build does, so no lane reaches it)
      (10, 0)      p0 = 1 / (1 + e^-10) = 0.9999546021312976, p1 = 1 / (1 + e^10) = 4.5397868702434395e-05. p0 is held to 1e-10:
                   it is 1 - p1 built in float64, where a float32 quotient is only within 3e-8
      (0, 0, 0, 0) 1/4 each, exactly; four times -inf: 1/4 each (a uniform line)
  the l1 penalty of the Cox model (survival/cox.mojo `cox_penalize`, lifelines' soft absolute value), at a = 1, beta = log 3,
  weight 2 (pen) times 5 (n), from a zero step
      l1 = 1       softabs = log(1 + 1/3) + log(1 + 3) = log(16 / 3) = 1.6739764335716716, tanh(beta / 2) = (3 - 1) / (3 + 1) = 1/2:
                   loglik -16.739764335716716, gradient -5, Hessian -10 (1 - 1/4) / 2 = -3.75"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.softmax64_line import softmax64_line
from survival.cox import CoxStep, cox_penalize


def _near(got: Float64, want: Float64, tolerance: Float64, what: String) raises:
    require(abs(got - want) <= tolerance, what + ": " + String(got) + ", not " + String(want))


def _line(scores: List[Float32], wanted: List[Float64], tolerance: List[Float64], what: String) raises:
    var x = scores.copy()
    var n = len(x)
    var words = List[Float32](length=2 * n, fill=Float32(0))
    softmax64_line(x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 0,
                   words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 0, n)
    for k in range(n):  # small-loop(two or four classes)
        var low = UInt64(bitcast[DType.uint32](words[2 * k]))
        var high = UInt64(bitcast[DType.uint32](words[2 * k + 1]))
        _near(bitcast[DType.float64]((high << 32) | low), wanted[k], tolerance[k], what + " class " + String(k))
    _ = x


def test_softmax64_line() raises:
    _line([10.0, 0.0], [0.9999546021312976, 4.5397868702434395e-05], [1e-10, 2e-11], "softmax of (10, 0)")
    var quarter: List[Float64] = [0.25, 0.25, 0.25, 0.25]
    var exact: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    _line([0.0, 0.0, 0.0, 0.0], quarter, exact, "softmax of equal scores")
    var none = bitcast[DType.float32](UInt32(0xFF800000))
    _line([none, none, none, none], quarter, exact, "softmax of -inf")


def test_cox_l1_penalty() raises:
    var step = CoxStep(1)
    var beta: List[Float64] = [1.0986122886681098]
    var weight: List[Float64] = [2.0]
    cox_penalize(step, beta, weight, 1.0, 1.0, 1, 5)
    _near(step.loglik, -16.739764335716716, 1e-13, "the l1 penalty")
    _near(step.grad[0], -5.0, 1e-14, "its gradient")
    _near(step.hess[0], -3.75, 1e-14, "its Hessian")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
