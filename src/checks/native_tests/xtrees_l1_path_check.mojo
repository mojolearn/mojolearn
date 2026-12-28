# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The feature selection of KernelExplainer's l1_reg (xtrees/agnostic_l1.mojo) where a coefficient of the lasso path
returns to zero, by hand.

Three columns of unit length, the products a = 3/4 between the first and each other and b = 1/4 between the other two,
and the products with the output (10, 9.75, 9). By hand, C the common correlation of the path:
    C 10 to 9     x1 alone; the others' correlations fall by 3/4 of its step 1: 9 and 8.25
    C 9 to 7.25   x1 and x2 (direction (4/7, 4/7), x3's correlation falls by 4/7 a unit): (2, 1, 0) after 1.75
    C 7.25 on     all three: inverse(H) (1, 1, 1) = (-2, 2, 2), since -2 + 3/4 x 4 = 1 and 3/4 x (-2) + 2 + 2/4 = 1. x1
                  comes back to 0 after 1, at C = 6.25: (0, 3, 2), and leaves
    C 6.25 on     x2 and x3, 4/5 each a unit; x1's correlation falls by 3/4 x 8/5 = 6/5 a unit, from 6.25 to -C
                  after 12.5 / 2.2 = 5.68, at C = 0.568, where it joins again with the other sign
The regression on the kept features takes the same matrix for the samples' and (10, 9.75, 9) for their products, and
the values add up to 10. With x2 and x3 kept, x2 = ((9.75 - 9) - 10 (1/4 - 1)) / (1 - 2/4 + 1) = 5.5 and x3 = 4.5. With
x1 and x2, x1 = ((10 - 9.75) - 10 (3/4 - 1)) / (1 - 6/4 + 1) = 5.5 and x2 = 4.5. With x1 alone, 10."""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from core.soft_f64 import SF64_ZERO, SF64_ONE
from xtrees.agnostic import U64P, I32P
from xtrees.agnostic_host import kselect_one
from xtrees.agnostic_l1 import KL1_FEATURES, KL1_LASSO, kl1_words, kl1_ints


def _words(values: List[Float64]) -> List[UInt64]:
    var held = List[UInt64](capacity=len(values))
    for v in values:  # small-loop: the case's numbers
        held.append(bitcast[DType.uint64](v))
    return held^


def _at(mut words: List[UInt64]) -> U64P:
    return words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _values(mode: Int, limit: Int, penalty: Float64) raises -> List[Float64]:
    """The three values; m = 1, so a penalty is half the common correlation."""
    var h = _words([1.0, 0.75, 0.75, 0.75, 1.0, 0.25, 0.75, 0.25, 1.0])
    var c = _words([10.0, 9.75, 9.0])
    var zeros = List[UInt64](length=3, fill=SF64_ZERO)
    var ones = List[UInt64](length=3, fill=SF64_ONE)
    var work = List[UInt64](length=kl1_words(3), fill=UInt64(0))
    var ints = List[Int32](length=kl1_ints(3), fill=Int32(0))
    var phi = List[UInt64](length=3, fill=UInt64(0))
    var hp = _at(h)
    var cp = _at(c)
    var zp = _at(zeros)
    kselect_one(3, 1, 1, mode, limit, bitcast[DType.uint64](penalty), hp, cp, zp, _at(ones), zp, hp, cp,
                bitcast[DType.uint64](Float64(10.0)), _at(work), ints.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                _at(phi))
    var got = List[Float64]()
    for f in range(3):  # small-loop: the features
        got.append(bitcast[DType.float64](phi[f]))
    _ = len(h)
    _ = len(c)
    _ = len(zeros)
    _ = len(ones)
    _ = len(work)
    _ = len(ints)
    _ = len(phi)
    return got^


def _same(got: List[Float64], want: List[Float64], what: String) raises:
    for f in range(3):  # small-loop: the features
        require(abs(got[f] - want[f]) <= 1e-12, what + ": value " + String(f) + " is " + String(got[f]) + ", by hand "
                + String(want[f]))


def test_a_dropped_feature_is_not_kept() raises:
    # C = 3.25, between the drop and the return
    _same(_values(KL1_LASSO, 0, 1.625), [0.0, 5.5, 4.5], "penalty 1.625")


def test_before_the_drop() raises:
    # C = 8, before x3 joins; C = 9.5, x1 alone
    _same(_values(KL1_LASSO, 0, 4.0), [5.5, 4.5, 0.0], "penalty 4")
    _same(_values(KL1_LASSO, 0, 4.75), [10.0, 0.0, 0.0], "penalty 4.75")


def test_the_dropped_feature_returns() raises:
    # C = 0.5, below 0.568: every feature is kept. With x3 = 10 - x1 - x2 the matrix of x1 and x2 is [[1/2, 3/4], [3/4,
    # 3/2]], the right side (1 + 2.5, 0.75 + 7.5) = (3.5, 8.25) and the determinant 3/16: x1 = (3.5 x 3/2 - 8.25 x 3/4) /
    # (3/16) = -5, x2 = (8.25 / 2 - 3.5 x 3/4) / (3/16) = 8, x3 = 7
    _same(_values(KL1_LASSO, 0, 0.25), [-5.0, 8.0, 7.0], "penalty 0.25")


def test_the_plain_path_drops_nothing() raises:
    # two steps of the least angle path take x1 and x2, three all of them
    _same(_values(KL1_FEATURES, 2, 0.0), [5.5, 4.5, 0.0], "num_features(2)")
    _same(_values(KL1_FEATURES, 3, 0.0), [-5.0, 8.0, 7.0], "num_features(3)")
    _same(_values(KL1_FEATURES, 0, 0.0), [0.0, 0.0, 0.0], "num_features(0)")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
