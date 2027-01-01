# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""splu_solve GIVEN THE FACTORIZATION ITSELF (lane w1437; decomposition/sparse_factor_handle.mojo): the RESULT splu answered, kept by the
caller and passed as `factor`. A = [[4, 1], [2, 3]] in its own order is L U with L = [[1, 0], [0.5, 1]], U = [[4, 1], [0, 2.5]], and no
row is exchanged. By hand, for the right side (5, 10):

    A x = b               z = (5, 7.5),  x = ((5 - 3) / 4, 7.5 / 2.5)      = (0.5, 3)
    A^T x = b             4 a + 2 b = 5, a + 3 b = 10                       = (-0.5, 3.5)
    U with 5 for 2.5      z = (5, 7.5),  x = ((5 - 1.5) / 4, 7.5 / 5)      = (0.875, 1.5)

WHAT EACH STEP SHOWS: the solves after the first use the plan it left: given the handle and a U with another number, the answer is the
factorization's (of L and U only the shapes and counts are looked at), and the same arrays without the handle answer their own. The plan
of A and the plan of A^T are two. A refused right side leaves the plan in its place. A factor of another order, a number that is no
RESULT and a RESULT of another function are refused in words. Fault arm: tools/identity_lanes/native_faults.checks."""
from std.memory import bitcast
from std.testing import TestSuite

from checks.native_tests.parity_b_common import Kw
from checks.native_tests.parity_c_common import Block
from checks.native_tests.parity_c_common2 import fn_call
from checks.native_tests.testsuite_cases import require
from core.function_call import FunctionView
from core.function_route import function_find, function_run
from core.result_store import result_release


def _kept(name: String, kw: Kw, key: String, values: List[Float32], n: Int) raises -> Int:
    """The RESULT handle of function `name` of one n x n float32 array: the caller's to free."""
    var shape: List[Int] = [n, n]
    var block = Block()
    block.f32(values, shape)
    var keys: List[String] = [key.copy()]
    var views = List[FunctionView]()
    views.append(FunctionView.ranked(Int(block.bytes[0].unsafe_ptr()), Int(block.ranks[0]), Int(block.dims[0].unsafe_ptr()),
                                     Int(block.dtypes[0])))
    var scalars = List[Float64](length=8, fill=0.0)
    var handle = function_run(function_find(name), kw.keys, kw.values, keys, views, List[FunctionView](), Int(scalars.unsafe_ptr()), 0)
    block.keep()
    _ = len(views)
    _ = len(scalars)
    require(handle != 0, name + " answers a RESULT")
    return handle


def _factored() raises -> Int:
    var a: List[Float32] = [4.0, 1.0, 2.0, 3.0]
    var kw = Kw()
    kw.put_text("permc_spec", "NATURAL")
    return _kept(String("sparse.linalg.splu"), kw, String("A"), a, 2)


def _solved(factor: Int, up: Float32, turned: Bool, b: List[Float32], order: Int = 2) raises -> List[Float32]:
    """splu_solve of L and U above (`up` the last number of U) bordered with ones to `order`, as dense arrays; factor 0: not given."""
    var square: List[Int] = [order, order]
    var line: List[Int] = [order]
    var l = List[Float32](length=order * order, fill=0.0)
    var u = List[Float32](length=order * order, fill=0.0)
    var natural = List[Int]()
    for i in range(order):  # small-loop(a check's rows)
        l[i * order + i] = 1.0
        u[i * order + i] = 1.0
        natural.append(i)
    l[order] = 0.5
    u[0] = 4.0
    u[1] = 1.0
    u[order + 1] = up
    var block = Block()
    block.f32(l, square)
    block.f32(u, square)
    block.i64(natural, line)
    block.i64(natural, line)
    block.f32(b, line)
    var keys: List[String] = [String("L"), String("U"), String("perm_r"), String("perm_c"), String("rhs")]
    var kw = Kw()
    if turned:
        kw.put_text("trans", "T")
    if factor != 0:
        kw.put_int("factor", factor)
    var fields = fn_call(String("sparse.linalg.splu_solve"), kw, keys, block)
    require(len(fields[0].data) == 4 * order, "x has " + String(len(fields[0].data)) + " bytes")
    var x = List[Float32]()
    for i in range(order):  # small-loop(a check's few words)
        var word = UInt32(0)
        for k in range(4):  # small-loop(a word's bytes)
            word |= UInt32(fields[0].data[4 * i + k]) << UInt32(8 * k)
        x.append(bitcast[DType.float32](word))
    return x^


def _expect(what: String, got: List[Float32], want: List[Float32]) raises:
    for i in range(len(want)):  # small-loop(a check's few words)
        require(got[i] == want[i], what + ": x[" + String(i) + "] is " + String(got[i]) + ", by hand " + String(want[i]))


def _refused(factor: Int, b: List[Float32], order: Int = 2) -> String:
    try:
        _ = _solved(factor, 2.5, False, b, order)
    except error:
        return String(error)
    return String("")


def _steps(factor: Int) raises:
    var b: List[Float32] = [5.0, 10.0]
    var own: List[Float32] = [0.5, 3.0]
    var turned: List[Float32] = [-0.5, 3.5]
    var other: List[Float32] = [0.875, 1.5]
    _expect("the first solve of the factorization", _solved(factor, 2.5, False, b), own)
    _expect("the second", _solved(factor, 2.5, False, b), own)
    _expect("another number in U, with the factorization", _solved(factor, 5.0, False, b), own)
    _expect("another number in U, without it", _solved(0, 5.0, False, b), other)
    _expect("trans='T'", _solved(factor, 2.5, True, b), turned)
    _expect("trans='T' again", _solved(factor, 2.5, True, b), turned)
    _expect("trans='N' after it", _solved(factor, 2.5, False, b), own)
    var zero = Float32(0.0)
    var bad: List[Float32] = [5.0, zero / zero]
    require("must not contain infs or NaNs" in _refused(factor, bad), "a NaN in the right side is refused")
    _expect("another number in U, after a refused right side", _solved(factor, 5.0, False, b), own)
    var three: List[Float32] = [5.0, 10.0, 1.0]
    require("are not the ones of factor" in _refused(factor, three, 3), "factors of another order are refused")


def test_a_factorization_given_back_is_solved_with() raises:
    var factor = _factored()
    try:
        _steps(factor)
    except error:
        result_release(factor)
        raise error^
    result_release(factor)


def test_what_is_no_factorization_is_refused() raises:
    var b: List[Float32] = [5.0, 10.0]
    require("factor is not what splu" in _refused(12345, b), "a number that is no RESULT is refused")
    var gone = _factored()
    result_release(gone)
    require("factor is not what splu" in _refused(gone, b), "a freed RESULT is refused")
    var a: List[Float32] = [4.0, 1.0, 2.0, 3.0]
    var pair = _kept(String("linalg.lu_factor"), Kw(), String("a"), a, 2)
    var said = _refused(pair, b)
    result_release(pair)
    require("factor is not what splu" in said, "lu_factor's RESULT is refused: '" + said + "'")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
