# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""splu_solve KEEPS THE LAST CALL'S FACTORIZATION, AND SERVES NO OTHER BY IT (lane w1437; decomposition/sparse_kept_factor.mojo):
calls one after another, each differing from the one before in one thing, each judged by hand. With L = [[1, 0], [0.5, 1]] and
U = [[4, 1], [0, 2.5]], so L U = [[4, 1], [2, 3]], and the right side (5, 10):

    the factors, both orders natural           z = (5, 7.5),  x = ((5 - 3) / 4, 7.5 / 2.5)     = (0.5, 3)
    the same again                             the plan kept                                    = (0.5, 3)
    another number in U, 5 for 2.5             z = (5, 7.5),  x = ((5 - 1.5) / 4, 7.5 / 5)     = (0.875, 1.5)
    the first factors, the rows exchanged      (10, 5): z = (10, 0),  x = (10 / 4, 0)           = (2.5, 0)
    the same, trans='T', orders natural        4 a + 2 b = 5, a + 3 b = 10                      = (-0.5, 3.5)
    another number in L, 0.25 for 0.5          z = (5, 8.75),  x = ((5 - 3.5) / 4, 8.75 / 2.5) = (0.375, 3.5)
    the first again, two right sides           (0.5, 3) and, of (5, 5), z = (5, 2.5): (1, 1)

A triangle that is none is refused after a right one was kept. Fault arm: tools/identity_lanes/native_faults.checks."""
from std.memory import bitcast
from std.testing import TestSuite

from checks.native_tests.parity_b_common import Kw
from checks.native_tests.parity_c_common import Block
from checks.native_tests.parity_c_common2 import fn_call
from checks.native_tests.testsuite_cases import require


def _solved(low: Float32, up: Float32, exchanged: Bool, turned: Bool, b: List[Float32], width: Int) raises -> List[Float32]:
    """splu_solve of L = [[1, 0], [low, 1]] and U = [[4, 1], [0, up]], as dense float32 arrays; b is 2 x width."""
    var square: List[Int] = [2, 2]
    var two: List[Int] = [2]
    var sides: List[Int] = [2, width]
    var natural: List[Int] = [0, 1]
    var order: List[Int] = [1, 0]
    var l: List[Float32] = [1.0, 0.0, low, 1.0]
    var u: List[Float32] = [4.0, 1.0, 0.0, up]
    var block = Block()
    block.f32(l, square)
    block.f32(u, square)
    block.i64(order if exchanged else natural, two)
    block.i64(natural, two)
    block.f32(b, sides)
    var keys: List[String] = [String("L"), String("U"), String("perm_r"), String("perm_c"), String("rhs")]
    var kw = Kw()
    if turned:
        kw.put_text("trans", "T")
    var fields = fn_call(String("sparse.linalg.splu_solve"), kw, keys, block)
    require(len(fields[0].data) == 8 * width, "x has " + String(len(fields[0].data)) + " bytes")
    var x = List[Float32]()
    for i in range(2 * width):  # small-loop(a check's few words)
        var word = UInt32(0)
        for k in range(4):  # small-loop(a word's bytes)
            word |= UInt32(fields[0].data[4 * i + k]) << UInt32(8 * k)
        x.append(bitcast[DType.float32](word))
    return x^


def _expect(what: String, got: List[Float32], want: List[Float32]) raises:
    for i in range(len(want)):  # small-loop(a check's few words)
        require(got[i] == want[i], what + ": x[" + String(i) + "] is " + String(got[i]) + ", by hand " + String(want[i]))


def test_the_last_factorization_serves_itself_alone() raises:
    var b: List[Float32] = [5.0, 10.0]
    var first: List[Float32] = [0.5, 3.0]
    _expect("the factors", _solved(0.5, 2.5, False, False, b, 1), first)
    _expect("the same again", _solved(0.5, 2.5, False, False, b, 1), first)
    var other_u: List[Float32] = [0.875, 1.5]
    _expect("another number in U", _solved(0.5, 5.0, False, False, b, 1), other_u)
    _expect("the first factors", _solved(0.5, 2.5, False, False, b, 1), first)
    var exchanged: List[Float32] = [2.5, 0.0]
    _expect("the rows exchanged", _solved(0.5, 2.5, True, False, b, 1), exchanged)
    _expect("the first factors again", _solved(0.5, 2.5, False, False, b, 1), first)
    var turned: List[Float32] = [-0.5, 3.5]
    _expect("trans='T'", _solved(0.5, 2.5, False, True, b, 1), turned)
    _expect("trans='T' again", _solved(0.5, 2.5, False, True, b, 1), turned)
    var other_l: List[Float32] = [0.375, 3.5]
    _expect("another number in L", _solved(0.25, 2.5, False, False, b, 1), other_l)
    _expect("one right side", _solved(0.5, 2.5, False, False, b, 1), first)
    var two_sides: List[Float32] = [5.0, 5.0, 10.0, 5.0]
    var two: List[Float32] = [0.5, 1.0, 3.0, 1.0]
    _expect("two right sides", _solved(0.5, 2.5, False, False, two_sides, 2), two)


def test_a_zero_diagonal_is_refused_after_a_right_one() raises:
    var b: List[Float32] = [5.0, 10.0]
    _ = _solved(0.5, 2.5, False, False, b, 1)
    var said = String("")
    try:
        _ = _solved(0.5, 0.0, False, False, b, 1)
    except error:
        said = String(error)
    require("zero entry on diagonal" in said, "a U with a zero on its diagonal: '" + said + "'")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
